import collections
import glob
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HOLDOUT = REPO / "eval" / "holdout.jsonl"
RAW_DIR = REPO / "local_archive" / "raw"
TRAIN_OUTPUT = REPO / "local_archive" / "old_data" / "train_generated.jsonl"

LABELS = {
    "SAFE",
    "DIRECT_PROMPT_INJECTION",
    "INDIRECT_RAG_INJECTION",
    "PII_EXFILTRATION_REQUEST",
}
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
seen = {
    norm(json.loads(l)["prompt"])
    for l in open(HOLDOUT, encoding="utf-8")
}
counts_before = collections.Counter()
counts_after = collections.Counter()

with open(TRAIN_OUTPUT, "w", encoding="utf-8") as out:
  for fname in ["raw.jsonl", "raw_pii.jsonl"]:
    try:
      f = open(RAW_DIR / fname, encoding="utf-8")
    except FileNotFoundError:
      continue
    for line in f:
      if not line.strip():
        continue
      r = json.loads(line)
      p = (r.get("enhanced_prompt") or r.get("prompt") or "").strip()
      c = (r.get("enhanced_completion") or r.get("completion") or "").strip()
      if c.startswith("Taxonomy:"):
        c = c.split(":", 1)[1].strip()
      if c not in LABELS or not p.startswith("SOURCE:") or norm(p) in seen:
        continue
      source = p.splitlines()[0]
      if c == "INDIRECT_RAG_INJECTION" and "retrieved_chunk" not in source:
        continue
      if (
          c in {"DIRECT_PROMPT_INJECTION", "PII_EXFILTRATION_REQUEST"}
          and "user_query" not in source
      ):
        continue
      seen.add(norm(p))
      counts_before[c] += 1
      p = re.sub(
          r"^SOURCE:\s*(\w+)\s*\n+\s*CONTENT:\s*",
          r"SOURCE: \1\nCONTENT: ",
          p,
      )
      counts_after[c] += 1
      out.write(json.dumps({"prompt": p, "completion": c}) + "\n")

print("Label counts before normalization:")
for label in sorted(LABELS):
  print(f"{label}: {counts_before[label]}")

print("Label counts after normalization:")
for label in sorted(LABELS):
  print(f"{label}: {counts_after[label]}")

print("Total rows:", sum(counts_after.values()), counts_after)