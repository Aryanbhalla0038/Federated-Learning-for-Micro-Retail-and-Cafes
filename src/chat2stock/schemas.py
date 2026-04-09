from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from dateutil import parser


@dataclass(slots=True)
class RawMessage:
    message_id: str
    source: str
    text: str
    timestamp: datetime | None = None
    author: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RawMessage":
        raw_timestamp = payload.get("timestamp")
        parsed_timestamp = parser.parse(raw_timestamp) if raw_timestamp else None
        return cls(
            message_id=str(payload["message_id"]),
            source=str(payload.get("source", "unknown")),
            text=str(payload.get("text", "")),
            timestamp=parsed_timestamp,
            author=payload.get("author"),
        )


@dataclass(slots=True)
class ExtractedOrder:
    message_id: str
    source: str
    item: str
    quantity: float
    normalized_text: str
    timestamp: datetime | None
    event_time: datetime | None
    confidence: float

    def to_record(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "source": self.source,
            "item": self.item,
            "quantity": self.quantity,
            "normalized_text": self.normalized_text,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "event_time": self.event_time.isoformat() if self.event_time else None,
            "confidence": round(self.confidence, 3),
        }
