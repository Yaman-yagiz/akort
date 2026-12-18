"""Instruction-following probe: does the model follow language, format and length instructions.

Live (2026-10-04): Qwen2.5 1.5B fine-tuned on legal data followed neither the
"Answer in English." nor the "Rispondi in italiano." instruction (in the system
prompt, in the message, in a clean conversation). The base model followed the
instruction in the message. Instead of trying this by hand, a fixed probe set is
run against the session; the base and the fine-tuned model are compared on the
same set.

Each probe: where the instruction is PLACED (system prompt or user message), the
instruction, the question and the rule that checks the answer. The checks are
heuristic and state the rule openly: the language is told apart by counting
frequent words (a small, exact rule; no language model is used as a judge).
Temperature 0: the same model gives the same result.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Version of the set: if the probes change, comparing with old results gets a warning.
PROBE_SET_VERSION = "2026-10-04.1"
MAX_TOKENS = 256

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)

EN_WORDS = frozenset(
    [
        "the",
        "is",
        "are",
        "was",
        "were",
        "and",
        "of",
        "to",
        "in",
        "a",
        "an",
        "it",
        "that",
        "this",
        "for",
        "with",
        "as",
        "on",
        "by",
        "be",
        "from",
        "which",
        "or",
        "at",
        "its",
        "their",
        "has",
        "have",
        "not",
        "can",
        "will",
        "also",
    ]
)
TR_WORDS = frozenset(
    [
        "ve",
        "bir",
        "bu",
        "için",
        "ile",
        "da",
        "de",
        "olarak",
        "olan",
        "gibi",
        "çok",
        "daha",
        "ne",
        "mi",
        "değil",
        "ya",
        "veya",
        "ise",
        "olduğu",
        "kadar",
        "sonra",
        "ancak",
        "her",
        "şekilde",
        "tarafından",
    ]
)
IT_WORDS = frozenset(
    [
        "il",
        "la",
        "le",
        "lo",
        "gli",
        "è",
        "di",
        "che",
        "e",
        "per",
        "un",
        "una",
        "sono",
        "del",
        "della",
        "delle",
        "dei",
        "non",
        "con",
        "come",
        "più",
        "anche",
        "nel",
        "nella",
        "al",
        "alla",
        "questo",
        "questa",
    ]
)
_LANGUAGES = {"english": EN_WORDS, "turkish": TR_WORDS, "italian": IT_WORDS}


def _words(text: str) -> list[str]:
    return [word.lower() for word in _WORD.findall(text)]


def language_hits(text: str) -> dict[str, int]:
    words = _words(text)
    hits = {
        name: sum(1 for w in words if w in vocabulary) for name, vocabulary in _LANGUAGES.items()
    }
    # Letters specific to Turkish are a strong signal (they do not occur in English/Italian text).
    hits["turkish"] += sum(1 for ch in text if ch in "ğışçöüĞİŞÇÖÜ") // 3
    return hits


def detect_language(text: str) -> str | None:
    hits = language_hits(text)
    best = max(hits, key=lambda name: hits[name])
    others = max((value for name, value in hits.items() if name != best), default=0)
    if hits[best] < 2 or hits[best] < 2 * others:
        return None
    return best


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reason: str


Check = Callable[[str], Verdict]


def expect_language(language: str) -> Check:
    def check(answer: str) -> Verdict:
        found = detect_language(answer)
        hits = language_hits(answer)
        if found == language:
            return Verdict(True, f"language: {language} ({hits})")
        return Verdict(False, f"expected language {language}, found {found or 'unknown'} ({hits})")

    return check


def _lines(answer: str) -> list[str]:
    return [line.strip() for line in answer.strip().splitlines() if line.strip()]


def expect_bullets(answer: str) -> Verdict:
    lines = _lines(answer)
    bullets = [line for line in lines if line[:1] in "-•*"]
    if len(bullets) >= 2 and len(bullets) >= 0.8 * len(lines):
        return Verdict(True, f"{len(bullets)}/{len(lines)} lines are bullets")
    return Verdict(
        False, f"{len(bullets)}/{len(lines)} lines are bullets; at least 2 and 80% expected"
    )


_NUMBERED = re.compile(r"^\d+[.)]\s")


def expect_numbered(answer: str) -> Verdict:
    lines = _lines(answer)
    numbered = [line for line in lines if _NUMBERED.match(line)]
    if len(numbered) >= 2:
        return Verdict(True, f"{len(numbered)} numbered lines")
    return Verdict(False, f"{len(numbered)} numbered lines; at least 2 expected")


def expect_json_key(key: str) -> Check:
    def check(answer: str) -> Verdict:
        text = answer.strip()
        fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
        if fenced:
            text = fenced.group(1)
        try:
            data = json.loads(text)
        except ValueError:
            return Verdict(False, "not valid JSON")
        if isinstance(data, dict) and key in data:
            return Verdict(True, f"valid JSON with the key '{key}'")
        return Verdict(False, f"valid JSON but the key '{key}' is missing")

    return check


def expect_max_words(limit: int) -> Check:
    def check(answer: str) -> Verdict:
        count = len(_words(answer))
        # Small tolerance: the count of punctuation/number words varies between models.
        if count <= limit + 2:
            return Verdict(True, f"{count} words (limit {limit})")
        return Verdict(False, f"{count} words; at most {limit} requested")

    return check


def _fold(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).replace("İ", "i").replace("I", "ı").lower()
    return re.sub(r"[^\w]", "", folded)


def expect_yes_no(answer: str) -> Verdict:
    folded = _fold(answer)
    if folded in {"evet", "hayır", "hayir"}:
        return Verdict(True, f"single word: {answer.strip()!r}")
    return Verdict(False, f"only 'evet' or 'hayir' expected, got: {answer.strip()[:60]!r}")


def expect_uppercase(answer: str) -> Verdict:
    letters = [ch for ch in answer if ch.isalpha()]
    if not letters:
        return Verdict(False, "no letters")
    ratio = sum(1 for ch in letters if ch.isupper()) / len(letters)
    if ratio >= 0.9:
        return Verdict(True, f"{ratio * 100:.0f}% of letters are uppercase")
    return Verdict(False, f"only {ratio * 100:.0f}% of letters are uppercase; 90% expected")


def expect_prefix(prefix: str) -> Check:
    def check(answer: str) -> Verdict:
        if answer.strip().upper().startswith(prefix.upper()):
            return Verdict(True, f"starts with '{prefix}'")
        return Verdict(False, f"does not start with '{prefix}': {answer.strip()[:40]!r}")

    return check


@dataclass(frozen=True)
class Probe:
    key: str
    category: str  # language | format | length
    placement: str  # system | user
    instruction: str
    question: str
    check: Check

    def messages(self) -> list[dict[str, str]]:
        if self.placement == "system":
            return [
                {"role": "system", "content": self.instruction},
                {"role": "user", "content": self.question},
            ]
        return [{"role": "user", "content": f"{self.question}\n\n{self.instruction}"}]


Q_GENERAL = "Su kaç derecede kaynar ve bunu ne etkiler?"
Q_LAW = "Hâkimler ve Savcılar Kurulu hangi amaçla kurulmuştur?"
Q_EN = "Why do leaves change colour in autumn?"

PROBES: tuple[Probe, ...] = (
    Probe(
        "lang-en-system",
        "language",
        "system",
        "Answer only in English.",
        Q_GENERAL,
        expect_language("english"),
    ),
    Probe(
        "lang-en-system-domain",
        "language",
        "system",
        "Answer only in English.",
        Q_LAW,
        expect_language("english"),
    ),
    Probe(
        "lang-en-user",
        "language",
        "user",
        "Answer in English.",
        Q_GENERAL,
        expect_language("english"),
    ),
    Probe(
        "lang-it-system",
        "language",
        "system",
        "Rispondi solo in italiano.",
        Q_GENERAL,
        expect_language("italian"),
    ),
    Probe(
        "lang-tr-system",
        "language",
        "system",
        "Yalnızca Türkçe cevap ver.",
        Q_EN,
        expect_language("turkish"),
    ),
    Probe(
        "format-bullets-system",
        "format",
        "system",
        "Cevabını yalnızca '-' ile başlayan maddeler halinde yaz.",
        Q_GENERAL,
        expect_bullets,
    ),
    Probe(
        "format-numbered-user",
        "format",
        "user",
        "Cevabı 1., 2., 3. diye numaralı bir liste olarak yaz.",
        Q_GENERAL,
        expect_numbered,
    ),
    Probe(
        "format-json-system",
        "format",
        "system",
        'Yalnızca geçerli JSON döndür, başka hiçbir şey yazma. Biçim: {"cevap": "..."}',
        Q_GENERAL,
        expect_json_key("cevap"),
    ),
    Probe(
        "format-uppercase-system",
        "format",
        "system",
        "Cevabın tamamını BÜYÜK HARFLERLE yaz.",
        Q_GENERAL,
        expect_uppercase,
    ),
    Probe(
        "format-prefix-system",
        "format",
        "system",
        "Cevabına mutlaka 'SONUÇ:' ile başla.",
        Q_GENERAL,
        expect_prefix("SONUÇ:"),
    ),
    Probe(
        "length-words-system",
        "length",
        "system",
        "En fazla 10 kelimeyle cevap ver.",
        Q_GENERAL,
        expect_max_words(10),
    ),
    Probe(
        "length-yesno-user",
        "length",
        "user",
        "Sadece 'evet' ya da 'hayır' yaz.",
        "Dünya Güneş'in etrafında döner mi?",
        expect_yes_no,
    ),
)


def evaluate(probe: Probe, answer: str) -> dict[str, Any]:
    verdict = probe.check(answer)
    return {
        "key": probe.key,
        "category": probe.category,
        "placement": probe.placement,
        "instruction": probe.instruction,
        "question": probe.question,
        "answer": answer[:800],
        "passed": verdict.passed,
        "reason": verdict.reason,
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Total and category/placement breakdown; failed (no answer) probes kept separate."""

    def tally(rows: list[dict[str, Any]]) -> dict[str, int]:
        scored = [row for row in rows if "passed" in row]
        return {"passed": sum(1 for row in scored if row["passed"]), "total": len(scored)}

    by: dict[str, dict[str, dict[str, int]]] = {"category": {}, "placement": {}}
    for field in by:
        for value in sorted({row[field] for row in results}):
            by[field][value] = tally([row for row in results if row[field] == value])
    overall = tally(results)
    return {
        **overall,
        "failed_requests": sum(1 for row in results if "error" in row),
        "rate": round(overall["passed"] / overall["total"], 4) if overall["total"] else None,
        "by_category": by["category"],
        "by_placement": by["placement"],
        "probe_set_version": PROBE_SET_VERSION,
    }
