from __future__ import annotations

from math import sqrt

import pandas as pd

from .forecasting import build_daily_item_demand, forecast_next_days
from .pipeline import process_messages
from .schemas import RawMessage


def _validate_columns(df: pd.DataFrame, required: set[str], frame_name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        columns = ", ".join(sorted(missing))
        raise ValueError(f"{frame_name} is missing required columns: {columns}")


def extraction_metrics(predicted: pd.DataFrame, ground_truth: pd.DataFrame) -> dict[str, float]:
    required = {"message_id", "item", "quantity"}
    _validate_columns(predicted, required, "predicted dataframe")
    _validate_columns(ground_truth, required, "ground truth dataframe")

    pred_pairs = {
        (str(row.message_id), str(row.item).strip().lower())
        for row in predicted[["message_id", "item"]].itertuples(index=False)
    }
    truth_pairs = {
        (str(row.message_id), str(row.item).strip().lower())
        for row in ground_truth[["message_id", "item"]].itertuples(index=False)
    }

    true_positive = len(pred_pairs & truth_pairs)
    false_positive = len(pred_pairs - truth_pairs)
    false_negative = len(truth_pairs - pred_pairs)

    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    pred_qty = predicted.copy()
    truth_qty = ground_truth.copy()
    pred_qty["item"] = pred_qty["item"].astype(str).str.lower().str.strip()
    truth_qty["item"] = truth_qty["item"].astype(str).str.lower().str.strip()

    qty_join = pred_qty[["message_id", "item", "quantity"]].merge(
        truth_qty[["message_id", "item", "quantity"]],
        on=["message_id", "item"],
        suffixes=("_pred", "_truth"),
        how="inner",
    )

    if qty_join.empty:
        quantity_mae = 0.0
    else:
        quantity_mae = float((qty_join["quantity_pred"] - qty_join["quantity_truth"]).abs().mean())

    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "quantity_mae": round(float(quantity_mae), 4),
        "true_positive": float(true_positive),
        "false_positive": float(false_positive),
        "false_negative": float(false_negative),
    }


def forecast_backtest_metrics(
    series: pd.Series,
    horizon: int = 7,
    model: str = "auto",
    interval_level: float = 0.9,
) -> dict[str, float]:
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if len(series) <= horizon:
        raise ValueError("Not enough observations for backtesting.")

    train = series.iloc[:-horizon]
    actual = series.iloc[-horizon:].astype(float).to_numpy()
    pred_df = forecast_next_days(train, horizon=horizon, model=model, interval_level=interval_level)
    predicted = pred_df["prediction"].astype(float).to_numpy()

    errors = predicted - actual
    mae = float(abs(errors).mean())
    rmse = float(sqrt((errors**2).mean()))

    denom = actual.copy()
    denom[denom == 0] = 1.0
    mape = float((abs(errors) / abs(denom)).mean() * 100)

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 4),
        "actual_total": round(float(actual.sum()), 4),
        "predicted_total": round(float(predicted.sum()), 4),
        "model": str(pred_df["model"].iloc[0]),
        "interval_level": interval_level,
    }


def run_full_benchmark(
    messages: list[RawMessage],
    ground_truth: pd.DataFrame,
    item: str | None = None,
    horizon: int = 7,
    model: str = "auto",
    interval_level: float = 0.9,
) -> dict[str, object]:
    structured = process_messages(messages)
    extraction = extraction_metrics(structured, ground_truth)

    normalized_item = (item or "").strip().lower()
    if not normalized_item:
        grouped = ground_truth.groupby(ground_truth["item"].astype(str).str.lower())["quantity"].sum()
        normalized_item = str(grouped.sort_values(ascending=False).index[0]) if not grouped.empty else ""

    if not normalized_item:
        forecast_metrics = {"mae": 0.0, "rmse": 0.0, "mape": 0.0, "actual_total": 0.0, "predicted_total": 0.0}
    else:
        demand_series = build_daily_item_demand(structured, item=normalized_item)
        if len(demand_series) <= horizon:
            forecast_metrics = {
                "mae": 0.0,
                "rmse": 0.0,
                "mape": 0.0,
                "actual_total": round(float(demand_series.sum()), 4),
                "predicted_total": 0.0,
                "model": model,
                "interval_level": interval_level,
                "note": "Need more data points for robust backtesting.",
            }
        else:
            forecast_metrics = forecast_backtest_metrics(
                demand_series,
                horizon=horizon,
                model=model,
                interval_level=interval_level,
            )

    return {
        "selected_item": normalized_item,
        "rows_processed": int(len(messages)),
        "rows_extracted": int(len(structured)),
        "extraction": extraction,
        "forecast": forecast_metrics,
    }
