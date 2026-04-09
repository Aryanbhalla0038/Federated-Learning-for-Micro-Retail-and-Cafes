import pandas as pd

from chat2stock.linguistics import analyze_message_frame, analyze_text_linguistics
from chat2stock.pricing import generate_combo_offer
from chat2stock.procurement import build_procurement_plan


def test_analyze_text_linguistics_detects_request_and_urgency() -> None:
    result = analyze_text_linguistics("Please jaldi send 3 chai now")
    assert result["intent"] == "order_request"
    assert result["urgency_score"] >= 0.6
    assert result["entity_count"] >= 1


def test_analyze_message_frame_outputs_columns() -> None:
    df = pd.DataFrame(
        {
            "message_id": ["m1"],
            "source": ["whatsapp"],
            "text": ["service bohot slow si"],
        }
    )
    out = analyze_message_frame(df)
    assert set(out.columns) >= {"intent", "speech_act", "urgency_score", "code_mix_score"}


def test_build_procurement_plan_returns_pending_actions() -> None:
    structured = pd.DataFrame(
        {
            "item": ["tea", "tea", "muffin"],
            "quantity": [6, 7, 2],
        }
    )
    forecast = pd.DataFrame(
        {
            "item": ["tea", "tea", "muffin"],
            "prediction": [8, 7, 1],
        }
    )
    inventory = pd.DataFrame(
        {
            "item": ["tea", "muffin"],
            "current_stock": [5, 20],
            "reorder_point": [10, 8],
            "pack_size": [5, 6],
            "lead_days": [2, 2],
            "supplier_name": ["Singh Dairy", "Bakers Hub"],
            "supplier_phone": ["9198", "9197"],
            "style": ["friendly_local", "formal"],
        }
    )

    plan = build_procurement_plan(structured, forecast, inventory)
    assert len(plan) >= 1
    assert plan[0]["approval_status"] == "pending_one_tap"
    assert "whatsapp_message" in plan[0]
    assert "xai_explanation" in plan[0]


def test_generate_combo_offer_contains_copy() -> None:
    structured = pd.DataFrame(
        {
            "item": ["tea", "tea", "muffin", "muffin", "croissant"],
            "quantity": [10, 8, 7, 6, 2],
        }
    )
    sentiment = pd.DataFrame(
        {
            "priority": ["normal", "high", "normal"],
        }
    )
    context = pd.DataFrame(
        {
            "date": pd.date_range("2026-04-01", periods=4, freq="D"),
            "rain_mm": [3, 4, 1, 2],
            "temp_c": [30, 28, 27, 26],
            "exam_flag": [0, 1, 1, 0],
            "holiday_flag": [0, 0, 0, 1],
            "festival_flag": [0, 0, 0, 0],
        }
    )

    offer = generate_combo_offer(structured, sentiment, context)
    assert "campaign_name" in offer
    assert "marketing_copy" in offer
    assert offer["discount_percent"] >= 8.0
    assert "xai_explanation" in offer
