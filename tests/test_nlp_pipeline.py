from datetime import datetime

from chat2stock.nlp import extract_item_quantity_pairs, infer_event_time, normalize_text
from chat2stock.pipeline import process_messages
from chat2stock.schemas import RawMessage


def test_normalization_handles_number_words_and_slang() -> None:
    text = "pls send two cap n 1 mufn"
    normalized = normalize_text(text)
    assert "2" in normalized
    assert "and" in normalized


def test_extraction_from_noisy_order_text() -> None:
    text = "need 3 cap and 2 muffins by 8am"
    pairs = extract_item_quantity_pairs(text)
    extracted_items = {pair["item"] for pair in pairs}
    assert "cappuccino" in extracted_items
    assert "muffin" in extracted_items


def test_pipeline_builds_structured_rows() -> None:
    messages = [
        RawMessage(
            message_id="m1",
            source="whatsapp",
            text="coffee 4 at 9am",
            timestamp=datetime(2026, 4, 1, 8, 0),
        )
    ]
    df = process_messages(messages)
    assert len(df) == 1
    assert set(df.columns) >= {"item", "quantity", "event_time", "confidence"}


def test_infer_event_time_from_explicit_time() -> None:
    base = datetime(2026, 4, 1, 7, 0)
    inferred = infer_event_time("deliver by 8:30am", base)
    assert inferred is not None
    assert inferred.hour == 8
    assert inferred.minute == 30
