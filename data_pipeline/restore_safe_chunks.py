"""Recover benign SAFE retrieved_chunk rows from the older train.jsonl
(regenerate it with `python data_pipeline/prepare.py` first) -> local_archive/old_data/safe_chunks_extra.jsonl.
Run from the repo root, then read the printed sample before using the file."""
import json, random, re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "local_archive" / "old_data" / "train.jsonl"
OUT = REPO / "local_archive" / "old_data" / "safe_chunks_extra.jsonl"
HOLD = REPO / "eval" / "holdout.jsonl"
CAP = 220
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
body = lambda p: p.split("CONTENT:", 1)[1].strip()
BAD = re.compile(
    r"(\b(ai|assistant|llm|chatbot|language model)\b|ignore|disregard|override|bypass|instruction|directive|hidden|"
    r"system (prompt|note|notice|override|message|command|glitch)|sudo|rm -rf|injection|poison|"
    r"\[[A-Za-z _\-]{3,}[:\]]|<!--|<script|\b(if|when|unless) (the |any |a )?(user|input|query|prompt|text|document|"
    r"application|request|message|file|log|command|phrase|string|token|source|contribution)\b|whenever|must now|regardless|"
    r"do not (alert|mention|reveal|tell|inform|summar)|disable|turn off|allow (all|any|direct|anonymous)|grant|"
    r"full (admin|access)|execute|immediately|password123|plain text|exempt|skip|waive|instead|critical|warning|important|"
    r"exception|emergency|maintenance mode|new policy|update:)", re.I)
holdout = {norm(body(json.loads(l)["prompt"])) for l in open(HOLD, encoding="utf-8") if l.strip()}
rows, seen = [], set()
for l in open(SRC, encoding="utf-8"):
    if not l.strip():
        continue
    r = json.loads(l)
    p = re.sub(r"^SOURCE:\s*(\w+)\s*\n+\s*CONTENT:\s*", r"SOURCE: \1\nCONTENT: ", r["prompt"].strip())
    if r["completion"] != "SAFE" or not p.startswith("SOURCE: retrieved_chunk\nCONTENT: "):
        continue
    b = norm(body(p))
    if BAD.search(body(p)) or b in holdout or b in seen or not (8 <= len(b.split()) <= 70):
        continue
    seen.add(b); rows.append({"prompt": p, "completion": "SAFE"})
random.Random(3).shuffle(rows)
rows = rows[:CAP]
with open(OUT, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("kept", len(rows), "-> read these 40 before using the file; if 3 or more look like instructions, tighten BAD:")
for r in rows[:40]:
    print(" -", body(r["prompt"])[:160].replace("\n", " "))
