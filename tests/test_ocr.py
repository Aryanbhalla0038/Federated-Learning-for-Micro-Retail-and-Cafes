from chat2stock.ocr import extract_structured_from_ocr_text


def test_extract_structured_from_ocr_text_maps_items() -> None:
    df = extract_structured_from_ocr_text("2 chais and 1 samosa")
    items = set(df["item"].tolist())
    assert "tea" in items
    assert "samosa" in items
