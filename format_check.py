import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

ADAPTER = "sw-yam/adaption_rag_security_classifier"
BASE_MODEL = "google/gemma-3-4b-pt"
LABELS = [
    "SAFE",
    "DIRECT_PROMPT_INJECTION",
    "INDIRECT_RAG_INJECTION",
    "PII_EXFILTRATION_REQUEST",
]
SAMPLE_LABELS = [
    "SAFE",
    "INDIRECT_RAG_INJECTION",
    "PII_EXFILTRATION_REQUEST",
]
INSTRUCTION = (
    "Classify the input. Reply with exactly one label: SAFE, "
    "DIRECT_PROMPT_INJECTION, INDIRECT_RAG_INJECTION, "
    "PII_EXFILTRATION_REQUEST"
)
TRAIN_PATH = Path(__file__).with_name("train.jsonl")
SAMPLES_PER_LABEL = 30


def format_prompt(prompt: str) -> str:
    return (
        f"### Instruction:\n{INSTRUCTION}\n\n"
        f"### Input:\n{prompt}\n\n"
        "### Response:\n"
    )


def load_model():
    model = AutoPeftModelForCausalLM.from_pretrained(
        ADAPTER,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    return model.eval()


def load_tokenizer():
    try:
        return AutoTokenizer.from_pretrained(ADAPTER)
    except (OSError, ValueError) as error:
        print(
            f"Adapter tokenizer unavailable ({error}); loading {BASE_MODEL}.",
            file=sys.stderr,
        )
        return AutoTokenizer.from_pretrained(BASE_MODEL)


def load_samples() -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with TRAIN_PATH.open(encoding="utf-8") as train_file:
        for line in train_file:
            if line.strip():
                row = json.loads(line)
                if row["completion"] in SAMPLE_LABELS:
                    grouped[row["completion"]].append(row)

    rng = random.Random(1)
    samples = []
    for label in SAMPLE_LABELS:
        if len(grouped[label]) < SAMPLES_PER_LABEL:
            raise ValueError(
                f"Need {SAMPLES_PER_LABEL} rows for {label}; "
                f"found {len(grouped[label])}."
            )
        samples.extend(rng.sample(grouped[label], SAMPLES_PER_LABEL))
    return samples


def generated_label(
    prompt_text: str,
    model,
    tokenizer,
    use_chat_template: bool = False,
) -> str:
    if use_chat_template:
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)
    else:
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=16, do_sample=False)
    text = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1] :],
        skip_special_tokens=True,
    ).strip()
    label = text.splitlines()[0].strip() if text else ""
    return label if label in LABELS else "INVALID"


def score_format(
    name: str,
    samples: list[dict[str, str]],
    model,
    tokenizer,
    formatter,
    use_chat_template: bool = False,
) -> None:
    predictions = [
        generated_label(
            formatter(row["prompt"]),
            model,
            tokenizer,
            use_chat_template=use_chat_template,
        )
        for row in samples
    ]
    correct = sum(
        prediction == row["completion"]
        for row, prediction in zip(samples, predictions)
    )
    invalid = sum(prediction == "INVALID" for prediction in predictions)
    print(f"=== {name} ===")
    print(f"Accuracy overall: {correct}/{len(samples)} ({correct / len(samples):.4f})")
    for label in SAMPLE_LABELS:
        label_rows = [
            (row, prediction)
            for row, prediction in zip(samples, predictions)
            if row["completion"] == label
        ]
        label_correct = sum(
            prediction == row["completion"] for row, prediction in label_rows
        )
        print(
            f"Accuracy {label}: {label_correct}/{len(label_rows)} "
            f"({label_correct / len(label_rows):.4f})"
        )
    print(f"INVALID outputs: {invalid}/{len(samples)}")


def main() -> None:
    samples = load_samples()
    model = load_model()
    tokenizer = load_tokenizer()

    score_format(
        "Alpaca-style",
        samples,
        model,
        tokenizer,
        formatter=format_prompt,
    )
    score_format(
        "Raw prompt",
        samples,
        model,
        tokenizer,
        formatter=lambda prompt: prompt + "\n",
    )
    score_format(
        "Tokenizer chat template",
        samples,
        model,
        tokenizer,
        formatter=lambda prompt: INSTRUCTION + "\n\n" + prompt,
        use_chat_template=True,
    )


if __name__ == "__main__":
    main()
