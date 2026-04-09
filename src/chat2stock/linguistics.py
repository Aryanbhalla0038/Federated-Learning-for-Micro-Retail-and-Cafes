from __future__ import annotations

import re

import pandas as pd

from .nlp import extract_item_quantity_pairs, normalize_text


REQUEST_MARKERS = {
    "need",
    "please",
    "send",
    "chahida",
    "de do",
    "arrange",
    "urgent",
}

COMPLAINT_MARKERS = {
    "slow",
    "late",
    "bad",
    "complaint",
    "cold",
    "issue",
    "problem",
}

APPRECIATION_MARKERS = {
    "great",
    "good",
    "thanks",
    "awesome",
    "mast",
    "vadiya",
}

URGENCY_MARKERS = {
    "asap": 1.0,
    "urgent": 0.9,
    "jaldi": 0.85,
    "immediately": 1.0,
    "today": 0.45,
    "now": 0.6,
}

PUNJABI_HINTS = {
    "bohot",
    "bahut",
    "vadiya",
    "wadhiya",
    "chahida",
    "jaldi",
    "si",
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z']+", text.lower())


def _language_mix(tokens: list[str]) -> dict[str, float]:
    if not tokens:
        return {"english_ratio": 0.0, "regional_ratio": 0.0, "code_mix_score": 0.0}

    regional_count = sum(1 for token in tokens if token in PUNJABI_HINTS)
    english_count = len(tokens) - regional_count

    english_ratio = english_count / len(tokens)
    regional_ratio = regional_count / len(tokens)
    code_mix_score = min(english_ratio, regional_ratio) * 2.0

    return {
        "english_ratio": round(float(english_ratio), 3),
        "regional_ratio": round(float(regional_ratio), 3),
        "code_mix_score": round(float(code_mix_score), 3),
    }


def _classify_intent(tokens: list[str]) -> str:
    token_set = set(tokens)
    if token_set & REQUEST_MARKERS:
        return "order_request"
    if token_set & COMPLAINT_MARKERS:
        return "complaint"
    if token_set & APPRECIATION_MARKERS:
        return "appreciation"
    return "informational"


def _urgency_score(tokens: list[str]) -> float:
    score = 0.0
    for token in tokens:
        score = max(score, URGENCY_MARKERS.get(token, 0.0))
    return round(float(score), 3)


def _speech_act(intent: str, urgency: float) -> str:
    if intent == "order_request" and urgency >= 0.8:
        return "directive_high_priority"
    if intent == "order_request":
        return "directive"
    if intent == "complaint":
        return "expressive_negative"
    if intent == "appreciation":
        return "expressive_positive"
    return "assertive"


def analyze_text_linguistics(text: str) -> dict[str, object]:
    normalized = normalize_text(text)
    tokens = _tokenize(normalized)
    lang = _language_mix(tokens)
    intent = _classify_intent(tokens)
    urgency = _urgency_score(tokens)
    speech_act = _speech_act(intent, urgency)
    entities = extract_item_quantity_pairs(text)

    politeness_markers = sum(1 for token in tokens if token in {"please", "thanks", "kindly"})
    politeness = "high" if politeness_markers >= 2 else "medium" if politeness_markers == 1 else "low"

    return {
        "normalized_text": normalized,
        "intent": intent,
        "speech_act": speech_act,
        "urgency_score": urgency,
        "politeness": politeness,
        "entity_count": len(entities),
        "entities": entities,
        **lang,
    }


def analyze_message_frame(df: pd.DataFrame, text_column: str = "text") -> pd.DataFrame:
    if text_column not in df.columns:
        raise ValueError(f"Dataframe must include '{text_column}' column")

    output_rows = []
    for row in df.to_dict(orient="records"):
        result = analyze_text_linguistics(str(row.get(text_column, "")))
        output_rows.append(
            {
                "message_id": row.get("message_id"),
                "source": row.get("source"),
                "intent": result["intent"],
                "speech_act": result["speech_act"],
                "urgency_score": result["urgency_score"],
                "politeness": result["politeness"],
                "code_mix_score": result["code_mix_score"],
                "entity_count": result["entity_count"],
                "entities": str(result["entities"]),
            }
        )

    return pd.DataFrame.from_records(output_rows)
