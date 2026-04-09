import pandas as pd

from chat2stock.ondevice import generate_private_insight
from chat2stock.sentiment import analyze_feedback_frame, analyze_feedback_text


def test_analyze_feedback_text_marks_high_priority_service_issue() -> None:
    result = analyze_feedback_text("Chai was ok but service bohot slow si")
    assert result["label"] == "negative"
    assert result["priority"] == "high"


def test_analyze_feedback_frame_outputs_expected_columns() -> None:
    df = pd.DataFrame({"message_id": ["m1"], "text": ["Mast taste and great chai"]})
    out = analyze_feedback_frame(df)
    assert set(out.columns) >= {"sentiment_label", "priority", "aspects"}


def test_generate_private_insight_fallback_without_model() -> None:
    structured = pd.DataFrame({"item": ["tea", "tea", "muffin"], "quantity": [2, 3, 1]})
    insight = generate_private_insight(structured, context_note="exam week")
    assert insight["engine"] in {"rule_local", "llama_cpp"}
    assert isinstance(insight["message"], str)
