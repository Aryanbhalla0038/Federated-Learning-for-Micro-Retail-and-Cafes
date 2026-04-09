from __future__ import annotations

from typing import Iterable

import pandas as pd

from .nlp import extract_item_quantity_pairs, infer_event_time, normalize_text
from .schemas import ExtractedOrder, RawMessage


def process_messages(messages: Iterable[RawMessage]) -> pd.DataFrame:
    records: list[dict[str, object]] = []

    for message in messages:
        normalized = normalize_text(message.text)
        extracted_pairs = extract_item_quantity_pairs(message.text)
        event_time = infer_event_time(message.text, message.timestamp)

        for pair in extracted_pairs:
            order = ExtractedOrder(
                message_id=message.message_id,
                source=message.source,
                item=str(pair["item"]),
                quantity=float(pair["quantity"]),
                normalized_text=normalized,
                timestamp=message.timestamp,
                event_time=event_time,
                confidence=float(pair["confidence"]),
            )
            records.append(order.to_record())

    if not records:
        return pd.DataFrame(
            columns=[
                "message_id",
                "source",
                "item",
                "quantity",
                "normalized_text",
                "timestamp",
                "event_time",
                "confidence",
            ]
        )

    return pd.DataFrame.from_records(records)
