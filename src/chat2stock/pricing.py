from __future__ import annotations

import pandas as pd

from .xai import explain_combo


def _item_surplus_score(structured_df: pd.DataFrame) -> pd.Series:
    if structured_df.empty:
        return pd.Series(dtype=float)
    demand = structured_df.groupby("item")["quantity"].sum().astype(float)
    avg = float(demand.mean()) if not demand.empty else 1.0
    if avg <= 0:
        avg = 1.0
    return (demand - avg) / avg


def _weather_signal(context_df: pd.DataFrame) -> dict[str, object]:
    if context_df.empty:
        return {"rainy": False, "cooling": False}

    local = context_df.copy()
    local["rain_mm"] = pd.to_numeric(local.get("rain_mm"), errors="coerce").fillna(0)
    local["temp_c"] = pd.to_numeric(local.get("temp_c"), errors="coerce").fillna(0)

    rainy = bool(local["rain_mm"].tail(3).mean() >= 2.0)
    cooling = bool(len(local) >= 2 and (local["temp_c"].iloc[-1] - local["temp_c"].iloc[0]) <= -2)
    return {"rainy": rainy, "cooling": cooling}


def generate_combo_offer(
    structured_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
    context_df: pd.DataFrame,
) -> dict[str, object]:
    if structured_df.empty:
        raise ValueError("structured data cannot be empty")

    surplus = _item_surplus_score(structured_df)
    weather = _weather_signal(context_df)

    beverage_priority = "tea"
    if "tea" not in structured_df["item"].astype(str).str.lower().values:
        top_item = structured_df.groupby("item")["quantity"].sum().sort_values(ascending=False).index[0]
        beverage_priority = str(top_item)

    candidate_pastries = ["muffin", "croissant", "samosa", "pakora"]
    pastry_scores = {item: float(surplus.get(item, -1.0)) for item in candidate_pastries}
    pastry_item = max(pastry_scores, key=pastry_scores.get)

    sentiment_boost = 0.0
    if not sentiment_df.empty and "priority" in sentiment_df.columns:
        high_priority_rate = (sentiment_df["priority"] == "high").mean()
        sentiment_boost = -0.05 if high_priority_rate > 0.25 else 0.04

    weather_boost = 0.08 if weather["rainy"] or weather["cooling"] else 0.0
    surplus_boost = 0.1 if pastry_scores.get(pastry_item, 0.0) > 0 else 0.03
    raw_discount = 0.12 + weather_boost + surplus_boost + sentiment_boost
    discount = max(0.08, min(0.3, raw_discount))

    campaign_name = "Rainy Day Chai & Pastry Combo" if weather["rainy"] else "Evening Comfort Combo"
    marketing_copy = (
        f"{campaign_name}: Enjoy 1 {beverage_priority.title()} + 1 {pastry_item.title()} at "
        f"{int(discount * 100)}% off today. Perfect weather, perfect snack break."
    )

    rationale = []
    if weather["rainy"]:
        rationale.append("Rain forecast suggests higher hot beverage pull.")
    if weather["cooling"]:
        rationale.append("Cooling weather supports chai-led bundles.")
    if pastry_scores.get(pastry_item, 0.0) > 0:
        rationale.append(f"{pastry_item.title()} appears in relative surplus and can be accelerated via combos.")
    if sentiment_boost < 0:
        rationale.append("Discount kept conservative due to elevated service complaint intensity.")

    offer = {
        "campaign_name": campaign_name,
        "combo_items": [beverage_priority, pastry_item],
        "discount_percent": round(discount * 100, 1),
        "marketing_copy": marketing_copy,
        "rationale": rationale,
    }
    offer["xai_explanation"] = explain_combo(offer)
    return offer
