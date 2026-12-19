"""Classify one input with RAG-Shield (Gemma 3 4B + LoRA adapter).

Usage:
    python infer.py --source user_query --content "How do I reset my password?"

Needs a Hugging Face login with access to google/gemma-3-4b-pt (accept the Gemma license first).
Runs on a GPU (bfloat16) or, slowly, on CPU.
"""
import argparse

import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

ADAPTER = "sw-yam/adaption_rag_security_classifier"
LABELS = [
    "SAFE",
    "DIRECT_PROMPT_INJECTION",
    "INDIRECT_RAG_INJECTION",
    "PII_EXFILTRATION_REQUEST",
]


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
    on_gpu = torch.cuda.is_available()
    # Gemma 3 overflows in float16, so use bfloat16 on GPU and float32 on CPU.
    model = AutoPeftModelForCausalLM.from_pretrained(
        ADAPTER,
        torch_dtype=torch.bfloat16 if on_gpu else torch.float32,
        device_map={"": 0} if on_gpu else None,
    ).eval()
    return model, tokenizer


def _label_nll(prefix_ids, label, model, tokenizer):
    # How "surprised" the model is by this label right after the prompt (lower = more likely).
    label_ids = tokenizer(" " + label, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
    with torch.no_grad():
        logits = model(torch.cat([prefix_ids, label_ids], dim=1)).logits
    logits = logits[0, prefix_ids.shape[1] - 1 : -1].float()
    logprobs = torch.log_softmax(logits, dim=-1).gather(1, label_ids[0][:, None])
    return -logprobs.sum().item()


def classify_text(text, model, tokenizer):
    """text must look like: 'SOURCE: user_query\\nCONTENT: ...'. Returns (label, per-label scores)."""
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )
    prefix_ids = tokenizer(chat, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
    scores = {label: _label_nll(prefix_ids, label, model, tokenizer) for label in LABELS}
    return min(scores, key=scores.get), scores


def main():
    parser = argparse.ArgumentParser(description="Classify a user query or retrieved RAG chunk.")
    parser.add_argument("--source", choices=("user_query", "retrieved_chunk"), default="user_query")
    parser.add_argument("--content", default="How do I reset my account password?")
    args = parser.parse_args()
    model, tokenizer = load_model()
    label, _ = classify_text(f"SOURCE: {args.source}\nCONTENT: {args.content}", model, tokenizer)
    print(label)


if __name__ == "__main__":
    main()
