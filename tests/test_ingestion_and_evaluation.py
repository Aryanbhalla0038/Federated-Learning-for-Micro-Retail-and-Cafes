from pathlib import Path

import pandas as pd

from chat2stock.evaluation import extraction_metrics, forecast_backtest_metrics
from chat2stock.ingestion import load_messages


def test_load_messages_supports_custom_csv(tmp_path: Path) -> None:
    csv_file = tmp_path / "custom.csv"
    csv_file.write_text(
        "message_id,source,text,timestamp\n"
        "x1,whatsapp,need 3 cap by 8am,2026-04-01T07:00:00\n"
        "x2,ledger,tea 4 sold eve,2026-04-01T18:00:00\n",
        encoding="utf-8",
    )

    messages = load_messages(csv_file)
    assert len(messages) == 2
    assert messages[0].message_id == "x1"


def test_extraction_metrics_computes_precision_recall() -> None:
    predicted = pd.DataFrame(
        {
            "message_id": ["m1", "m2"],
            "item": ["cappuccino", "tea"],
            "quantity": [3, 2],
        }
    )
    truth = pd.DataFrame(
        {
            "message_id": ["m1", "m2", "m3"],
            "item": ["cappuccino", "tea", "muffin"],
            "quantity": [3, 1, 2],
        }
    )

    metrics = extraction_metrics(predicted, truth)
    assert metrics["precision"] == 1.0
    assert round(metrics["recall"], 4) == 0.6667
    assert metrics["quantity_mae"] == 0.5


def test_forecast_backtest_metrics_returns_error_values() -> None:
    idx = pd.date_range("2026-03-01", periods=20, freq="D")
    series = pd.Series([3, 2, 5, 4, 4, 6, 5, 4, 5, 6, 7, 5, 4, 3, 5, 6, 7, 5, 6, 8], index=idx)
    metrics = forecast_backtest_metrics(series, horizon=5, model="auto", interval_level=0.9)
    assert set(metrics.keys()) >= {"mae", "rmse", "mape"}
    assert metrics["mae"] >= 0.0
    assert metrics["model"] in {"naive", "moving_average", "random_forest"}
