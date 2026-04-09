from __future__ import annotations

import pandas as pd

from .contextual import load_context_data
from .forecasting import build_daily_item_demand, forecast_next_days
from .ingestion import load_messages
from .pipeline import process_messages
from .pricing import generate_combo_offer
from .procurement import build_procurement_plan, load_inventory_data
from .sentiment import analyze_feedback_frame
from .xai import explain_testbed_cycle


def _iter_checkpoints(total: int, step_size: int) -> list[int]:
    if total <= 0:
        return []
    checkpoints = list(range(step_size, total + 1, step_size))
    if checkpoints[-1] != total:
        checkpoints.append(total)
    return checkpoints


def run_live_testbed(
    message_file: str,
    inventory_file: str,
    context_file: str,
    step_size: int = 2,
    horizon: int = 7,
) -> dict[str, object]:
    if step_size < 1:
        raise ValueError("step_size must be >= 1")

    messages = load_messages(message_file)
    inventory_df = load_inventory_data(inventory_file)
    context_df = load_context_data(context_file)

    cycles = []
    for cycle_id, checkpoint in enumerate(_iter_checkpoints(len(messages), step_size), start=1):
        seen = messages[:checkpoint]
        structured = process_messages(seen)
        if structured.empty:
            continue

        raw_rows = [
            {"message_id": msg.message_id, "source": msg.source, "text": msg.text}
            for msg in seen
        ]
        sentiment_df = analyze_feedback_frame(pd.DataFrame.from_records(raw_rows), text_column="text")

        forecast_rows = []
        for row in inventory_df.to_dict(orient="records"):
            item = str(row["item"]).strip().lower()
            series = build_daily_item_demand(structured, item=item)
            if series.empty:
                continue
            f = forecast_next_days(series, horizon=horizon)
            for rec in f.to_dict(orient="records"):
                forecast_rows.append(
                    {
                        "item": item,
                        "date": rec["date"],
                        "prediction": rec["prediction"],
                    }
                )

        forecast_df = pd.DataFrame.from_records(forecast_rows)
        actions = (
            build_procurement_plan(structured, forecast_df, inventory_df)
            if not forecast_df.empty
            else []
        )

        try:
            combo = generate_combo_offer(structured, sentiment_df, context_df)
        except Exception:
            combo = {
                "campaign_name": "No combo",
                "combo_items": [],
                "discount_percent": 0.0,
                "marketing_copy": "Insufficient data for combo generation.",
                "rationale": [],
            }

        top_item_series = structured.groupby("item")["quantity"].sum().sort_values(ascending=False)
        top_item = str(top_item_series.index[0]) if not top_item_series.empty else "n/a"

        cycles.append(
            {
                "cycle_id": cycle_id,
                "rows_seen": checkpoint,
                "top_item": top_item,
                "forecast_rows": int(len(forecast_df)),
                "procurement_actions": actions,
                "combo_offer": combo,
                "xai_explanation": explain_testbed_cycle(
                    cycle_id=cycle_id,
                    rows_seen=checkpoint,
                    action_count=len(actions),
                    top_item=top_item,
                ),
            }
        )

    return {
        "total_messages": len(messages),
        "cycles": cycles,
    }
