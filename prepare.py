import collections
import glob
import json
import re

LABELS = {
    "SAFE",
    "DIRECT_PROMPT_INJECTION",
    "INDIRECT_RAG_INJECTION",
    "PII_EXFILTRATION_REQUEST",
}
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
seen = {
    norm(json.loads(l)["prompt"])
    for l in open("eval/holdout.jsonl", encoding="utf-8")
}
counts = collections.Counter()

with open("train.jsonl", "w", encoding="utf-8") as out:
  for fname in ["raw.jsonl", "raw_pii.jsonl"]:
    try:
      f = open(fname, encoding="utf-8")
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
      counts[c] += 1
      out.write(json.dumps({"prompt": p, "completion": c}) + "\n")

print("Total balanced rows:", sum(counts.values()), counts)