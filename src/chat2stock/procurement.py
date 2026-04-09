from __future__ import annotations

import uuid

import pandas as pd

from .xai import explain_procurement


def load_inventory_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"item", "current_stock", "reorder_point", "supplier_name", "supplier_phone"}
    missing = required - set(df.columns)
    if missing:
        columns = ", ".join(sorted(missing))
        raise ValueError(f"Inventory file missing required columns: {columns}")

    if "pack_size" not in df.columns:
        df["pack_size"] = 1.0
    if "lead_days" not in df.columns:
        df["lead_days"] = 2
    if "style" not in df.columns:
        df["style"] = "friendly_local"

    numeric_cols = ["current_stock", "reorder_point", "pack_size", "lead_days"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    return df


def detect_procurement_actions(
    structured_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    safety_factor: float = 1.2,
) -> list[dict[str, object]]:
    if structured_df.empty or forecast_df.empty or inventory_df.empty:
        return []

    recent_avg = structured_df.groupby("item")["quantity"].mean().to_dict()
    horizon_totals = forecast_df.groupby("item")["prediction"].sum().to_dict()

    actions: list[dict[str, object]] = []
    for row in inventory_df.to_dict(orient="records"):
        item = str(row["item"]).strip().lower()
        current_stock = float(row["current_stock"])
        reorder_point = float(row["reorder_point"])
        lead_days = int(max(row.get("lead_days", 2), 1))
        pack_size = float(max(row.get("pack_size", 1.0), 1.0))

        predicted_horizon = float(horizon_totals.get(item, 0.0))
        daily = float(recent_avg.get(item, 0.0))
        lead_demand = daily * lead_days
        required = max(predicted_horizon, lead_demand) * safety_factor

        projected_remaining = current_stock - predicted_horizon
        is_shortage = projected_remaining <= reorder_point
        if not is_shortage:
            continue

        reorder_qty = max(required - projected_remaining, reorder_point - projected_remaining, 0.0)
        packs = int((reorder_qty + pack_size - 1) // pack_size)
        final_qty = max(float(packs * pack_size), pack_size)

        actions.append(
            {
                "item": item,
                "supplier_name": row["supplier_name"],
                "supplier_phone": str(row["supplier_phone"]),
                "style": row.get("style", "friendly_local"),
                "projected_remaining": round(projected_remaining, 2),
                "reorder_quantity": round(final_qty, 2),
                "confidence": round(min(0.97, 0.65 + (predicted_horizon / (current_stock + 1.0))), 3),
                "approval_token": str(uuid.uuid4()),
            }
        )

    return actions


def draft_supplier_whatsapp_message(action: dict[str, object]) -> str:
    style = str(action.get("style", "friendly_local"))
    item = str(action["item"])
    qty = action["reorder_quantity"]
    supplier = str(action["supplier_name"])
    projected = action["projected_remaining"]

    if style == "formal":
        return (
            f"Hello {supplier}, please arrange {qty} units of {item} for tomorrow delivery. "
            f"Our projected remaining stock is {projected}. Kindly confirm availability."
        )

    return (
        f"Sat Sri Akal {supplier} ji, {item} da stock low ho reha hai. "
        f"Please kal tak {qty} units bhej dena. Projected stock {projected}. Dhannvaad!"
    )


def build_procurement_plan(
    structured_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
) -> list[dict[str, object]]:
    actions = detect_procurement_actions(structured_df, forecast_df, inventory_df)
    enriched = []
    for action in actions:
        payload = dict(action)
        payload["whatsapp_message"] = draft_supplier_whatsapp_message(action)
        payload["approval_status"] = "pending_one_tap"
        payload["xai_explanation"] = explain_procurement(payload)
        enriched.append(payload)
    return enriched
