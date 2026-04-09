from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .schemas import RawMessage


def load_jsonl_messages(path: str | Path) -> list[RawMessage]:
    input_path = Path(path)
    messages: list[RawMessage] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} in {input_path}") from exc
            messages.append(RawMessage.from_dict(payload))
    return messages


def load_csv_messages(path: str | Path) -> list[RawMessage]:
    input_path = Path(path)
    try:
        df = pd.read_csv(input_path)
    except Exception as exc:
        raise ValueError(f"Could not read CSV file: {input_path}") from exc

    required_columns = {"message_id", "text"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"CSV is missing required columns: {missing}")

    if "source" not in df.columns:
        df["source"] = "custom"

    messages: list[RawMessage] = []
    for record in df.to_dict(orient="records"):
        cleaned = {
            "message_id": str(record.get("message_id", "")).strip(),
            "source": str(record.get("source", "custom") or "custom").strip(),
            "text": str(record.get("text", "") or "").strip(),
            "timestamp": record.get("timestamp"),
            "author": record.get("author"),
        }
        if not cleaned["message_id"] or not cleaned["text"]:
            continue
        messages.append(RawMessage.from_dict(cleaned))

    return messages


def load_messages(path: str | Path) -> list[RawMessage]:
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix == ".jsonl":
        return load_jsonl_messages(input_path)
    if suffix == ".csv":
        return load_csv_messages(input_path)

    raise ValueError("Unsupported input format. Use .jsonl or .csv")
