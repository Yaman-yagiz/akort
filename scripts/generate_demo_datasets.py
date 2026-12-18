#!/usr/bin/env python3
"""Generates the demo datasets (Section 16).

- text classification: ~500 rows, cybersecurity log classification
- LLM SFT: ~200 examples, instruction format
- embedding: ~150 triplets (anchor/positive/negative)

Deterministic (fixed seed); the same input always produces the same file.
Usage: python scripts/generate_demo_datasets.py [output-dir]
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

SEED = 20240917

IP_OCTETS = [10, 172, 192, 45, 88, 203]
PATHS = ["/admin", "/login", "/api/v1/users", "/wp-admin", "/index.php", "/search"]
USER_AGENTS = [
    "Mozilla/5.0 (X11; Linux x86_64)",
    "curl/8.4.0",
    "python-requests/2.31.0",
    "sqlmap/1.7",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
]

ATTACK_TEMPLATES: dict[str, list[str]] = {
    "sql_injection": [
        'GET {path}?id=1 OR 1=1 -- HTTP/1.1" 200 {size} "{ua}"',
        'GET {path}?user=admin\' UNION SELECT NULL,NULL-- HTTP/1.1" 500 {size} "{ua}"',
        'POST {path} body="q=1;DROP TABLE users" HTTP/1.1" 403 {size} "{ua}"',
        'GET {path}?id=1\' AND SLEEP(5)-- HTTP/1.1" 200 {size} "{ua}"',
    ],
    "brute_force": [
        'POST /login HTTP/1.1" 401 {size} attempt={attempt} user=admin src={ip}',
        'POST /login HTTP/1.1" 401 {size} attempt={attempt} user=root src={ip}',
        "sshd[{pid}]: Failed password for invalid user admin from {ip} port {port} ssh2",
        "sshd[{pid}]: Failed password for root from {ip} port {port} ssh2",
    ],
    "path_traversal": [
        'GET {path}?file=../../../../etc/passwd HTTP/1.1" 404 {size} "{ua}"',
        'GET /download?name=..%2f..%2fetc%2fshadow HTTP/1.1" 403 {size} "{ua}"',
        'GET {path}/../../windows/win.ini HTTP/1.1" 400 {size} "{ua}"',
    ],
    "xss": [
        'GET /search?q=<script>alert(1)</script> HTTP/1.1" 200 {size} "{ua}"',
        'POST /comment body="<img src=x onerror=alert(document.cookie)>" HTTP/1.1" 200 {size}',
        'GET /profile?name=%3Csvg%2Fonload%3Dalert%281%29%3E HTTP/1.1" 200 {size}',
    ],
    "benign": [
        'GET {path} HTTP/1.1" 200 {size} "{ua}"',
        'GET /static/app.css HTTP/1.1" 304 {size} "{ua}"',
        'POST /api/v1/orders HTTP/1.1" 201 {size} "{ua}"',
        'GET /health HTTP/1.1" 200 12 "kube-probe/1.28"',
        "sshd[{pid}]: Accepted publickey for deploy from {ip} port {port} ssh2",
    ],
}

# Typical imbalance in cybersecurity: benign dominates.
CLASS_WEIGHTS = {
    "benign": 0.62,
    "brute_force": 0.14,
    "sql_injection": 0.11,
    "path_traversal": 0.07,
    "xss": 0.06,
}

SFT_TOPICS = [
    (
        "Which attack type does the following log line show?",
        "{log}",
        "Verdict: {label_name}. {explanation}",
    ),
    (
        "Describe the first step a SOC analyst should take for this alert.",
        "{alert}",
        "{first_step}",
    ),
    (
        "Summarize the given event as a short incident note.",
        "{alert}",
        "{summary}",
    ),
]

LABEL_NAMES = {
    "sql_injection": "SQL injection",
    "brute_force": "Brute-force attempt",
    "path_traversal": "Path traversal",
    "xss": "Cross-site scripting (XSS)",
    "benign": "Benign traffic",
}

EXPLANATIONS = {
    "sql_injection": "SQL syntax was injected into a query parameter.",
    "brute_force": "Many failed authentications came from the same source in a short time.",
    "path_traversal": "The request path tries to escape the application root.",
    "xss": "An executable script was placed in an input field.",
    "benign": "The status code is expected and the request pattern looks normal.",
}

FIRST_STEPS = {
    "sql_injection": (
        "First block requests to the affected endpoint with a temporary WAF rule, "
        "then check the application logs for any query that succeeded."
    ),
    "brute_force": (
        "Block the source IP temporarily and check whether any of the targeted "
        "accounts had a successful login."
    ),
    "path_traversal": (
        "Review the file access logs on the server and confirm whether any "
        "sensitive files were read."
    ),
    "xss": (
        "Check the output encoding on the affected page and confirm that the "
        "session cookies are marked HttpOnly."
    ),
    "benign": "No action needed; log the event for reference and review the thresholds.",
}


def _log_line(rng: random.Random, label: str) -> str:
    template = rng.choice(ATTACK_TEMPLATES[label])
    return template.format(
        path=rng.choice(PATHS),
        size=rng.randint(120, 9800),
        ua=rng.choice(USER_AGENTS),
        ip=(
            f"{rng.choice(IP_OCTETS)}.{rng.randint(0, 255)}."
            f"{rng.randint(0, 255)}.{rng.randint(1, 254)}"
        ),
        attempt=rng.randint(2, 48),
        pid=rng.randint(1000, 60000),
        port=rng.randint(1024, 65535),
    )


def generate_classification(count: int = 500) -> list[dict[str, str]]:
    rng = random.Random(SEED)
    labels = list(CLASS_WEIGHTS)
    weights = [CLASS_WEIGHTS[label] for label in labels]
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    while len(rows) < count:
        label = rng.choices(labels, weights=weights, k=1)[0]
        text = _log_line(rng, label)
        if text in seen:
            continue
        seen.add(text)
        rows.append({"text": text, "label": label})
    return rows


def generate_sft(count: int = 200) -> list[dict[str, object]]:
    rng = random.Random(SEED + 1)
    labels = [label for label in CLASS_WEIGHTS if label != "benign"] + ["benign"]
    rows: list[dict[str, object]] = []
    while len(rows) < count:
        label = rng.choice(labels)
        log_line = _log_line(rng, label)
        instruction, input_template, output_template = rng.choice(SFT_TOPICS)
        alert = f"Alert: {LABEL_NAMES[label]} - source log: {log_line}"
        rows.append(
            {
                "instruction": instruction,
                "input": input_template.format(log=log_line, alert=alert),
                "output": output_template.format(
                    label_name=LABEL_NAMES[label],
                    explanation=EXPLANATIONS[label],
                    first_step=FIRST_STEPS[label],
                    summary=(
                        f"An event in the {LABEL_NAMES[label]} category was observed. "
                        f"{EXPLANATIONS[label]} Recommended first step: {FIRST_STEPS[label]}"
                    ),
                ),
            }
        )
    return rows


def generate_embedding(count: int = 150) -> list[dict[str, object]]:
    rng = random.Random(SEED + 2)
    labels = list(CLASS_WEIGHTS)
    rows: list[dict[str, object]] = []
    while len(rows) < count:
        label = rng.choice(labels)
        other = rng.choice([item for item in labels if item != label])
        rows.append(
            {
                "anchor": _log_line(rng, label),
                "positive": _log_line(rng, label),
                "negative": _log_line(rng, other),
            }
        )
    return rows


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    print(f"{path}: {len(rows)} rows")


def main() -> int:
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("scripts/demo_data")
    write_jsonl(output / "cyber_logs_classification.jsonl", generate_classification())
    write_jsonl(output / "cyber_sft_instruction.jsonl", generate_sft())
    write_jsonl(output / "cyber_embedding_triplets.jsonl", generate_embedding())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
