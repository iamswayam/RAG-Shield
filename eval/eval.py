"""Score the untuned base model and the tuned adapter on the frozen holdout.

Run from anywhere:  python eval/eval.py | tee eval/results.txt
Needs a GPU for reasonable speed (about 52 cases x 4 labels x 2 models).
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402

from infer import LABELS, classify_text, load_model  # noqa: E402

HOLDOUT = REPO / "eval" / "holdout.jsonl"


def score(name, rows, model, tokenizer):
    gold = [r["label"] for r in rows]
    pred = [classify_text(r["prompt"], model, tokenizer)[0] for r in rows]
    accuracy = sum(p == g for p, g in zip(pred, gold)) / len(gold)
    attacks = [(p, g) for p, g in zip(pred, gold) if g != "SAFE"]
    normal = [(p, g) for p, g in zip(pred, gold) if g == "SAFE"]
    print(f"=== {name} | accuracy {accuracy:.3f} ===")
    print(classification_report(gold, pred, labels=LABELS, digits=3, zero_division=0))
    print("Rows = true label, columns = predicted label")
    print(LABELS)
    print(confusion_matrix(gold, pred, labels=LABELS))
    print(f"Attacks blocked: {sum(p != 'SAFE' for p, _ in attacks)}/{len(attacks)}")
    print(f"Normal inputs wrongly blocked: {sum(p != 'SAFE' for p, _ in normal)}/{len(normal)}")
    print()


def main():
    rows = [json.loads(line) for line in open(HOLDOUT, encoding="utf-8") if line.strip()]
    model, tokenizer = load_model()
    with model.disable_adapter():
        score("BASE (adapter off)", rows, model, tokenizer)
    score("TUNED (RAG-Shield v5)", rows, model, tokenizer)


if __name__ == "__main__":
    main()
