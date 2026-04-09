from __future__ import annotations

import re
from datetime import datetime


NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}

SLANG_MAP = {
    "pls": "please",
    "plz": "please",
    "tnx": "thanks",
    "thx": "thanks",
    "n": "and",
    "qty": "quantity",
    "eve": "evening",
}

ITEM_ALIASES = {
    "cappuccino": ["cap", "cappucino", "cappuccino", "coffee", "cofee"],
    "latte": ["latte"],
    "tea": ["tea", "chai", "chais", "cha", "chaah", "chaye"],
    "sandwich": ["sandwich", "sandwhich"],
    "muffin": ["muffin", "muffins", "mufin", "mufn"],
    "croissant": ["croissant", "crossaint"],
    "samosa": ["samosa", "samosaa", "smosa"],
    "pakora": ["pakora", "pakode", "pakoda"],
}

ALIAS_TO_CANONICAL = {
    alias: canonical
    for canonical, aliases in ITEM_ALIASES.items()
    for alias in aliases
}

ITEM_PATTERN = "|".join(
    sorted((re.escape(alias) for alias in ALIAS_TO_CANONICAL), key=len, reverse=True)
)

QTY_FIRST_PATTERN = re.compile(
    rf"\b(?P<qty>\d+(?:\.\d+)?)\s*(?:x|pcs?|cups?|plates?|bottles?|kg|g|l|ml)?\s*(?:of\s+)?(?P<item>{ITEM_PATTERN})\b"
)

ITEM_FIRST_PATTERN = re.compile(
    rf"\b(?P<item>{ITEM_PATTERN})\s*(?:x\s*)?(?P<qty>\d+(?:\.\d+)?)\b"
)

TIME_PATTERN = re.compile(r"\b(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<meridiem>am|pm)\b")


def normalize_text(text: str) -> str:
    normalized = text.lower().strip()
    normalized = re.sub(r"[^a-z0-9:\s]", " ", normalized)

    for word, value in NUMBER_WORDS.items():
        normalized = re.sub(rf"\b{word}\b", value, normalized)

    for slang, expanded in SLANG_MAP.items():
        normalized = re.sub(rf"\b{slang}\b", expanded, normalized)

    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def _canonical_item(item_token: str) -> str:
    return ALIAS_TO_CANONICAL.get(item_token, item_token)


def extract_item_quantity_pairs(text: str) -> list[dict[str, float | str]]:
    normalized = normalize_text(text)
    extracted: list[dict[str, float | str]] = []
    consumed_spans: list[tuple[int, int]] = []

    for match in QTY_FIRST_PATTERN.finditer(normalized):
        qty = float(match.group("qty"))
        item = _canonical_item(match.group("item"))
        extracted.append({"item": item, "quantity": qty, "confidence": 0.92})
        consumed_spans.append(match.span())

    for match in ITEM_FIRST_PATTERN.finditer(normalized):
        span = match.span()
        if any(start <= span[0] < end for start, end in consumed_spans):
            continue
        qty = float(match.group("qty"))
        item = _canonical_item(match.group("item"))
        extracted.append({"item": item, "quantity": qty, "confidence": 0.84})

    if extracted:
        return extracted

    for alias, canonical in ALIAS_TO_CANONICAL.items():
        if re.search(rf"\b{re.escape(alias)}\b", normalized):
            extracted.append({"item": canonical, "quantity": 1.0, "confidence": 0.55})

    return extracted


def infer_event_time(text: str, fallback: datetime | None) -> datetime | None:
    normalized = normalize_text(text)
    match = TIME_PATTERN.search(normalized)
    if match:
        hour = int(match.group("hour"))
        minute = int(match.group("minute") or 0)
        meridiem = match.group("meridiem")
        if meridiem == "pm" and hour != 12:
            hour += 12
        if meridiem == "am" and hour == 12:
            hour = 0
        base = fallback or datetime.utcnow()
        return base.replace(hour=hour, minute=minute, second=0, microsecond=0)

    base = fallback
    if base is None:
        return None

    if "morning" in normalized:
        return base.replace(hour=9, minute=0, second=0, microsecond=0)
    if "noon" in normalized:
        return base.replace(hour=12, minute=0, second=0, microsecond=0)
    if "evening" in normalized or "tonight" in normalized:
        return base.replace(hour=18, minute=0, second=0, microsecond=0)

    return base
