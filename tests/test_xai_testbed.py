import json

from chat2stock.testbed import run_live_testbed


def test_run_live_testbed_generates_cycles(tmp_path) -> None:
    messages_file = tmp_path / "messages.jsonl"
    inventory_file = tmp_path / "inventory.csv"
    context_file = tmp_path / "context.csv"

    messages_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "message_id": "m1",
                        "source": "whatsapp",
                        "text": "need 4 chai by 8am",
                        "timestamp": "2026-04-01T07:00:00",
                    }
                ),
                json.dumps(
                    {
                        "message_id": "m2",
                        "source": "whatsapp",
                        "text": "need 3 tea now",
                        "timestamp": "2026-04-01T09:00:00",
                    }
                ),
                json.dumps(
                    {
                        "message_id": "m3",
                        "source": "ledger",
                        "text": "tea 5 sold evening",
                        "timestamp": "2026-04-02T18:00:00",
                    }
                ),
                json.dumps(
                    {
                        "message_id": "m4",
                        "source": "feedback",
                        "text": "service bohot slow si",
                        "timestamp": "2026-04-02T19:00:00",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    inventory_file.write_text(
        "item,current_stock,reorder_point,pack_size,lead_days,supplier_name,supplier_phone\n"
        "tea,6,8,5,2,Singh Dairy,9198\n",
        encoding="utf-8",
    )

    context_file.write_text(
        "date,exam_flag,holiday_flag,festival_flag,temp_c,rain_mm\n"
        "2026-04-02,1,0,0,26,1\n"
        "2026-04-03,1,0,1,24,3\n",
        encoding="utf-8",
    )

    report = run_live_testbed(
        message_file=str(messages_file),
        inventory_file=str(inventory_file),
        context_file=str(context_file),
        step_size=2,
        horizon=3,
    )
    assert report["total_messages"] == 4
    assert len(report["cycles"]) >= 2
    assert "xai_explanation" in report["cycles"][0]
