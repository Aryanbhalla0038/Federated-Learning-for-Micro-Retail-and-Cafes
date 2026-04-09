from __future__ import annotations

import re

import pandas as pd


POSITIVE_LEXICON = {
    "good": 1.0,
    "great": 1.4,
    "awesome": 1.7,
    "mast": 1.5,
    "vadiya": 1.2,
    "wadhiya": 1.2,
    "tasty": 1.3,
    "fresh": 1.1,
}

NEGATIVE_LEXICON = {
    "bad": -1.3,
    "slow": -1.4,
    "late": -1.2,
    "cold": -0.8,
    "meh": -0.6,
    "bekaar": -1.5,
    "bura": -1.2,
    "ghatia": -1.8,
    "delay": -1.3,
}

INTENSIFIERS = {
    "bohot": 1.4,
    "bahut": 1.4,
    "very": 1.35,
    "too": 1.25,
    "zyada": 1.3,
}

ASPECT_KEYWORDS = {
    "service": {"service", "staff", "slow", "late", "wait", "delivery"},
    "taste": {"taste", "chai", "coffee", "latte", "flavor", "tasty"},
    "price": {"price", "cost", "expensive", "cheap", "mehnga"},
    "ambience": {"ambience", "crowd", "space", "noise", "seating"},
}


def _tokenize(text: str) -> list[str]:
    normalized = re.sub(r"[^a-zA-Z\s]", " ", text.lower())
    return [tok for tok in normalized.split() if tok]


def analyze_feedback_text(text: str) -> dict[str, object]:
    tokens = _tokenize(text)
    if not tokens:
        return {
            "score": 0.0,
            "label": "neutral",
            "intensity": "low",
            "aspects": [],
            "priority": "normal",
        }

    score = 0.0
    for idx, token in enumerate(tokens):
        weight = POSITIVE_LEXICON.get(token, 0.0) + NEGATIVE_LEXICON.get(token, 0.0)
        if weight == 0:
            continue

        prev = tokens[idx - 1] if idx > 0 else ""
        if prev in INTENSIFIERS:
            weight *= INTENSIFIERS[prev]
        score += weight

    abs_score = abs(score)
    if abs_score < 0.8:
        intensity = "low"
    elif abs_score < 1.8:
        intensity = "medium"
    else:
        intensity = "high"

    if score > 0.4:
        label = "positive"
    elif score < -0.4:
        label = "negative"
    else:
        label = "neutral"

    token_set = set(tokens)
    aspects = [aspect for aspect, words in ASPECT_KEYWORDS.items() if token_set & words]

    priority = "high" if label == "negative" and ("service" in aspects or intensity == "high") else "normal"

    return {
        "score": round(float(score), 3),
        "label": label,
        "intensity": intensity,
        "aspects": aspects,
        "priority": priority,
    }


def analyze_feedback_frame(df: pd.DataFrame, text_column: str = "text") -> pd.DataFrame:
    if text_column not in df.columns:
        raise ValueError(f"Dataframe must include '{text_column}' column")

    records = []
    for row in df.to_dict(orient="records"):
        feedback = analyze_feedback_text(str(row.get(text_column, "")))
        records.append(
            {
                "message_id": row.get("message_id"),
                "text": row.get(text_column),
                "sentiment_label": feedback["label"],
                "sentiment_score": feedback["score"],
                "intensity": feedback["intensity"],
                "aspects": ",".join(feedback["aspects"]),
                "priority": feedback["priority"],
            }
        )

    return pd.DataFrame.from_records(records)
