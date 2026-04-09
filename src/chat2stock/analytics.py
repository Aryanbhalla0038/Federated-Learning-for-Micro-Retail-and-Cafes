from __future__ import annotations

import pandas as pd


def demand_summary(df: pd.DataFrame) -> dict[str, object]:
    if df.empty:
        return {"total_orders": 0, "total_quantity": 0.0, "top_items": {}}

    top_items = (
        df.groupby("item")["quantity"].sum().sort_values(ascending=False).head(10).to_dict()
    )
    return {
        "total_orders": int(len(df)),
        "total_quantity": float(df["quantity"].sum()),
        "top_items": {str(k): float(v) for k, v in top_items.items()},
    }
