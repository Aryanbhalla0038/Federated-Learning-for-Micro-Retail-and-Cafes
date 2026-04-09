from __future__ import annotations

import numpy as np
import pandas as pd


def explain_forecast(
    item: str,
    series: pd.Series,
    predictions: np.ndarray,
    model: str,
    horizon: int,
    external_drivers: list[str] | None = None,
) -> str:
    history = series.astype(float).to_numpy()
    recent_avg = float(np.mean(history[-7:])) if len(history) >= 7 else float(np.mean(history))
    recent_avg = recent_avg if recent_avg > 0 else 1.0
    forecast_total = float(np.sum(predictions))
    baseline_total = recent_avg * horizon
    change_pct = ((forecast_total - baseline_total) / baseline_total) * 100.0
    direction = "increase" if change_pct >= 0 else "decrease"
    drivers = external_drivers or []
    driver_text = " + ".join(drivers[:2]) if drivers else "recent demand pattern and seasonality"
    return (
        f"Forecasting {item} with {model} suggests a {abs(change_pct):.1f}% {direction} over the next {horizon} days because of {driver_text}."
    )


def explain_procurement(action: dict[str, object]) -> str:
    item = str(action.get("item", "item"))
    remaining = float(action.get("projected_remaining", 0.0))
    reorder_qty = float(action.get("reorder_quantity", 0.0))
    confidence = float(action.get("confidence", 0.0))
    return (
        f"Reorder {reorder_qty:.1f} units of {item} because projected stock is {remaining:.1f}, below safety threshold, with confidence {confidence:.2f}."
    )


def explain_combo(offer: dict[str, object]) -> str:
    combo = offer.get("combo_items", [])
    combo_text = " + ".join(str(x) for x in combo) if combo else "selected items"
    discount = float(offer.get("discount_percent", 0.0))
    rationale = offer.get("rationale", [])
    reason = rationale[0] if rationale else "forecasted demand and sentiment conditions"
    return f"Generated {combo_text} combo at {discount:.1f}% off because {reason}"


def explain_testbed_cycle(
    cycle_id: int,
    rows_seen: int,
    action_count: int,
    top_item: str,
) -> str:
    return (
        f"Live cycle {cycle_id} processed {rows_seen} messages, highlighted {top_item} as top demand, and produced {action_count} procurement actions."
    )
