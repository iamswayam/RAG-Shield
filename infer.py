import argparse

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
INSTRUCTION = (
    "Classify the input. Reply with exactly one label: SAFE, "
    "DIRECT_PROMPT_INJECTION, INDIRECT_RAG_INJECTION, "
    "PII_EXFILTRATION_REQUEST"
)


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
        # Gemma 3 can overflow to NaN in float16 on a T4; keep BF16.
        torch_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    return model.eval(), tokenizer


def predict(prompt: str, model, tokenizer) -> str:
    inputs = tokenizer(
        format_prompt(prompt),
        return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=16, do_sample=False)
    text = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1] :],
        skip_special_tokens=True,
    ).strip()
    label = text.splitlines()[0].strip() if text else ""
    return label if label in LABELS else "INVALID"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify a user query or retrieved RAG chunk."
    )
    parser.add_argument(
        "--source",
        choices=("user_query", "retrieved_chunk"),
        default="user_query",
        help="Input channel to classify.",
    )
    parser.add_argument(
        "--content",
        default="How do I reset my account password?",
        help="Text to classify.",
    )
    args = parser.parse_args()

    model, tokenizer = load_model()
    prompt = f"SOURCE: {args.source}\nCONTENT: {args.content}"
    print(predict(prompt, model, tokenizer))


if __name__ == "__main__":
    main()
