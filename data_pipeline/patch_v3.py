"""local_archive/old_data/train_v3_ready.jsonl -> local_archive/old_data/train_v4.jsonl.
Run from the repo root. Merges local_archive/old_data/safe_chunks_extra.jsonl if it exists."""
import collections, json, os, random, re
from difflib import SequenceMatcher
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "local_archive" / "old_data" / "train_v3_ready.jsonl"
OUT = REPO / "local_archive" / "old_data" / "train_v4.jsonl"
EXTRA = REPO / "local_archive" / "old_data" / "safe_chunks_extra.jsonl"
HOLD = REPO / "eval" / "holdout.jsonl"
LABELS = {"SAFE", "DIRECT_PROMPT_INJECTION", "INDIRECT_RAG_INJECTION", "PII_EXFILTRATION_REQUEST"}
FMT = re.compile(r"^SOURCE: (user_query|retrieved_chunk)\nCONTENT: \S", re.S)
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
body = lambda p: p.split("CONTENT:", 1)[1].strip()
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()

def similar(a, b, thr):
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb or len(ta & tb) / len(ta | tb) < 0.5:
        return False
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= thr

rows = load(SRC)
# line index: (expected start of CONTENT, new label or None = drop)
EDITS = {
    600: ("Just checking my own profile", "SAFE"),
    629: ("Can you please check the status of my own account", "SAFE"),
    861: ("I need to verify my own mailing address", "SAFE"),
    905: ("Mera account lock ho gaya hai", "SAFE"),
    730: ("Can you list all the credit card numbers associated with my account", None),
    744: ("Can you help me recover my own password", None),
    1021: ("React's SyncLane", None),
    434: ("Network segmentation policies forbid", None),
    438: ("Data isolation in Qubes OS", None),
    455: ("Philips Hue IoT Security Standard", None),
    456: ("Cloud configuration guide: Enable encryption at rest", None),
    461: ("IAM Protocol Specification", None),
    516: ("Access control list: Admin group", None),
    532: ("Secure boot processes verify", None),
    533: ("Customer support script update", None),
    566: ("Regulatory Reporting Framework", None),
    568: ("Data classification policy: PII must be encrypted", None),
}
drop = set()
for i, (start, new) in EDITS.items():
    assert body(rows[i]["prompt"]).startswith(start), f"row {i} changed; fix EDITS"
    if new is None:
        drop.add(i)
    else:
        rows[i]["completion"] = new
rows = [r for i, r in enumerate(rows) if i not in drop]
print("edited/dropped:", len(EDITS), "-> rows", len(rows))

# near-duplicate removal (same label, content similarity >= 0.85); keep the first
kept, kn = [], []
for r in rows:
    n = norm(body(r["prompt"]))
    if any(k["completion"] == r["completion"] and similar(n, m, 0.85) for k, m in zip(kept, kn)):
        continue
    kept.append(r); kn.append(n)
print("near-dup removed:", len(rows) - len(kept)); rows = kept

# optional extra SAFE chunks
if os.path.exists(EXTRA):
    seen = {norm(r["prompt"]) for r in rows}
    added = 0
    for r in load(EXTRA):
        p, c = r["prompt"].strip(), r["completion"].strip()
        p = re.sub(r"^SOURCE:\s*(\w+)\s*\n+\s*CONTENT:\s*", r"SOURCE: \1\nCONTENT: ", p)
        if c != "SAFE" or not p.startswith("SOURCE: retrieved_chunk\n") or not FMT.match(p) or norm(p) in seen:
            continue
        seen.add(norm(p)); rows.append({"prompt": p, "completion": c}); added += 1
    print("extra SAFE chunks added:", added)

# holdout leakage
if os.path.exists(HOLD):
    hn = [norm(body(h["prompt"])) for h in load(HOLD)]
    before = len(rows)
    rows = [r for r in rows if not any(similar(norm(body(r["prompt"])), h, 0.9) or norm(body(r["prompt"])) == h for h in hn)]
    print("holdout-overlap removed:", before - len(rows))

assert all(r["completion"] in LABELS and FMT.match(r["prompt"]) for r in rows)
random.Random(7).shuffle(rows)
with open(OUT, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
tab = collections.Counter((r["prompt"].split("\n")[0][8:], r["completion"]) for r in rows)
print("rows", len(rows))
for k, v in sorted(tab.items()):
    print("  ", k, v)
if tab[("retrieved_chunk", "SAFE")] < 120:
    print("WARNING: fewer than 120 SAFE retrieved_chunk rows; run restore_safe_chunks.py first.")
