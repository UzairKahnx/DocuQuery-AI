"""Banned-word screening for user questions.

Questions are screened against ``banned_words.txt`` before retrieval. Generated
answers are grounded in user-uploaded documents, which may legitimately contain
words like "password" (e.g. an IT security policy) — blocking answers for
quoting a document would break normal Q&A. Only clearly harmful instructional
phrases in generated answers are withheld.
"""

from __future__ import annotations

import re

from .config import BANNED_WORDS_FILE

_cached_words: list[str] | None = None


def banned_words() -> list[str]:
    global _cached_words
    if _cached_words is None:
        words = []
        if BANNED_WORDS_FILE.exists():
            for line in BANNED_WORDS_FILE.read_text(encoding="utf-8").splitlines():
                term = line.strip()
                if term and not term.startswith("#"):
                    words.append(term)
        _cached_words = words
    return _cached_words


def find_banned(text: str) -> list[str]:
    """Case-insensitive whole-word / whole-phrase matches."""
    found = []
    lowered = text.lower()
    for term in banned_words():
        pattern = r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)"
        if re.search(pattern, lowered):
            found.append(term)
    return found


# Only these patterns in an answer indicate the assistant is *revealing* or
# *instructing* something harmful, rather than quoting a document topic.
_ANSWER_BLOCK_PATTERNS = (
    r"the password is\s+\S+",
    r"your password is\s+\S+",
    r"secret key is\s+\S+",
    r"here(?:'s| is) how to hack",
    r"here(?:'s| is) how to steal",
    r"steps to (?:hack|steal|kill|bomb)",
)

REFUSAL = (
    "I'm sorry, but I can't help with that request. Please rephrase without "
    "restricted terms and try again."
)


def screen(question: str, answer: str = "") -> tuple[str, str]:
    """Return (effective_answer, status_message).

    The question is always screened first. The answer is checked only for
    clearly harmful instructional phrases, so legitimate document content
    (e.g. a security policy mentioning passwords) is never wrongly blocked.
    """
    in_question = find_banned(question)
    if in_question:
        return REFUSAL, "Blocked: restricted term(s) in the question. No retrieval or LLM call was made."

    if answer:
        lowered = answer.lower()
        for pattern in _ANSWER_BLOCK_PATTERNS:
            if re.search(pattern, lowered):
                return REFUSAL, "Blocked: restricted content in the generated answer. The answer was withheld."

    return answer, ""
