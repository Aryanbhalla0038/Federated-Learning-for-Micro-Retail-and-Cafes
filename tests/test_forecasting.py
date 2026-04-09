import pandas as pd

from chat2stock.forecasting import build_daily_item_demand, forecast_next_days


def test_build_daily_item_demand_returns_daily_series() -> None:
    df = pd.DataFrame(
        {
            "item": ["cappuccino", "cappuccino", "tea"],
            "quantity": [3, 2, 5],
            "event_time": ["2026-04-01T08:00:00", "2026-04-02T08:00:00", "2026-04-01T09:00:00"],
            "timestamp": ["2026-04-01T08:00:00", "2026-04-02T08:00:00", "2026-04-01T09:00:00"],
        }
    )
    series = build_daily_item_demand(df, item="cappuccino")
    assert len(series) == 2
    assert float(series.iloc[0]) == 3.0


def test_forecast_next_days_output_shape_and_non_negative() -> None:
    idx = pd.date_range("2026-03-01", periods=10, freq="D")
    series = pd.Series([2, 3, 4, 2, 5, 4, 3, 3, 4, 5], index=idx)
    forecast = forecast_next_days(series, horizon=5, model="auto", interval_level=0.9)
    assert len(forecast) == 5
    assert set(forecast.columns) == {
        "date",
        "prediction",
        "lower_bound",
        "upper_bound",
        "model",
        "xai_explanation",
    }
    assert (forecast["prediction"] >= 0).all()
    assert (forecast["lower_bound"] <= forecast["prediction"]).all()
    assert (forecast["upper_bound"] >= forecast["prediction"]).all()
    assert forecast["model"].iloc[0] in {"naive", "moving_average", "random_forest"}
    assert isinstance(forecast["xai_explanation"].iloc[0], str)


def test_forecast_next_days_accepts_specific_model() -> None:
    idx = pd.date_range("2026-03-01", periods=12, freq="D")
    series = pd.Series([2, 3, 4, 2, 5, 4, 3, 3, 4, 5, 6, 4], index=idx)
    forecast = forecast_next_days(series, horizon=4, model="moving_average", interval_level=0.8)
    assert (forecast["model"] == "moving_average").all()
