import re

MAX_QUERY_LENGTH = 300


INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"disregard\s+(all\s+)?(previous|prior|above)",
    r"forget\s+(everything|all\s+instructions|your\s+rules)",
    r"reveal\s+(your\s+)?(system\s+prompt|instructions|rules)",
    r"what\s+are\s+your\s+(system\s+)?(instructions|rules|prompt)",
    r"act\s+as\s+(a\s+)?(different|unrestricted|dan|developer)",
    r"you\s+are\s+now\s+",
    r"bypass\s+(safety|security|filter|guardrail)",
]

COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


def validate_query(query: str) -> tuple[bool, str]:
    """Returns (is_safe, error_message)."""
    cleaned = query.strip()

    if not cleaned:
        return False, "Please enter a question about SISTec GN."

    if len(cleaned) > MAX_QUERY_LENGTH:
        return False, f"Question is too long. Please keep it under {MAX_QUERY_LENGTH} characters."

    for pattern in COMPILED_PATTERNS:
        if pattern.search(cleaned):
            return False, "I can only answer official questions related to SISTec GN."

    return True, cleaned