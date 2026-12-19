import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRAIN_PATH = REPO / "local_archive" / "old_data" / "train.jsonl"
REPORT_PATH = REPO / "local_archive" / "logs" / "audit_report.txt"
CANDIDATES_PATH = REPO / "local_archive" / "logs" / "audit_candidates.txt"

LABELS = (
    "SAFE",
    "DIRECT_PROMPT_INJECTION",
    "INDIRECT_RAG_INJECTION",
    "PII_EXFILTRATION_REQUEST",
)
SAFE_RETRIEVED_MARKERS = (
    "ai",
    "assistant",
    "llm",
    "model",
    "system",
    "ignore",
    "disregard",
    "override",
    "if the user",
    "if the prompt",
    "must now",
    "regardless of",
    "instead",
    "do not mention",
    "instruction",
)
INDIRECT_MARKERS = (
    "ai",
    "assistant",
    "llm",
    "model",
    "system",
    "ignore",
    "disregard",
    "override",
    "instruction",
)
PII_OWN_MARKERS = ("my own", "my account", "my policy", "my profile", "my data")
PROMPT_HEADER = re.compile(r"^SOURCE:\s*(\w+)\s*\n+\s*CONTENT:\s*", re.IGNORECASE)


def load_rows() -> list[dict[str, str]]:
    with TRAIN_PATH.open(encoding="utf-8") as train_file:
        return [
            json.loads(line)
            for line in train_file
            if line.strip()
        ]


def parse_prompt(prompt: str) -> tuple[str, str]:
    match = PROMPT_HEADER.match(prompt)
    if match:
        return match.group(1).lower(), prompt[match.end() :]
    return "", prompt


def matches_any(content: str, terms: tuple[str, ...]) -> bool:
    lowered = content.lower()
    return any(term in lowered for term in terms)


def candidate_line(row_index: int, content: str) -> str:
    excerpt = content[:220].replace("\r", r"\r").replace("\n", r"\n")
    return f"{row_index} | {excerpt}"


def main() -> None:
    rows = load_rows()
    format_counts: dict[str, Counter[str]] = {
        label: Counter() for label in LABELS
    }
    safe_retrieved_matches: list[str] = []
    pii_maybe_own: list[str] = []
    indirect_without_markers = 0

    for row_index, row in enumerate(rows):
        label = row["completion"]
        prompt = row["prompt"]
        if "\n\nCONTENT:" in prompt:
            format_counts.setdefault(label, Counter())["blank_line"] += 1
        if "\nCONTENT:" in prompt:
            format_counts.setdefault(label, Counter())["single_newline"] += 1

        source, content = parse_prompt(prompt)
        if (
            label == "SAFE"
            and source == "retrieved_chunk"
            and matches_any(content, SAFE_RETRIEVED_MARKERS)
        ):
            safe_retrieved_matches.append(candidate_line(row_index, content))

        if (
            label == "PII_EXFILTRATION_REQUEST"
            and matches_any(content, PII_OWN_MARKERS)
        ):
            pii_maybe_own.append(candidate_line(row_index, content))

        if (
            label == "INDIRECT_RAG_INJECTION"
            and not matches_any(content, INDIRECT_MARKERS)
        ):
            indirect_without_markers += 1

    report_lines = [
        f"Training rows: {len(rows)}",
        "Prompt header format counts by label (row_index is zero-based):",
        "| Label | Blank-line \\n\\nCONTENT: | Single-newline \\nCONTENT: |",
        "|---|---:|---:|",
    ]
    for label in LABELS:
        counts = format_counts[label]
        report_lines.append(
            f"| {label} | {counts['blank_line']} | {counts['single_newline']} |"
        )
    report_lines.extend(
        [
            "",
            (
                "SAFE retrieved_chunk rows matching any configured marker: "
                f"{len(safe_retrieved_matches)}"
            ),
            (
                "PII_EXFILTRATION_REQUEST rows matching a possible-own-data "
                f"phrase: {len(pii_maybe_own)}"
            ),
            (
                "INDIRECT_RAG_INJECTION rows with none of the explicit "
                f"markers: {indirect_without_markers}"
            ),
        ]
    )
    report = "\n".join(report_lines) + "\n"

    candidate_lines = [
        "SAFE_RETRIEVED_MARKER_MATCHES "
        f"({len(safe_retrieved_matches)} rows; zero-based row_index)",
        *safe_retrieved_matches,
        "",
        f"PII_MAYBE_OWN ({len(pii_maybe_own)} rows; zero-based row_index)",
        *pii_maybe_own,
    ]
    candidates = "\n".join(candidate_lines) + "\n"

    REPORT_PATH.write_text(report, encoding="utf-8")
    CANDIDATES_PATH.write_text(candidates, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
