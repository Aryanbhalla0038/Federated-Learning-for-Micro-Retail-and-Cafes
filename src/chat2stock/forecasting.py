from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .xai import explain_forecast


def build_daily_item_demand(df: pd.DataFrame, item: str) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)

    item_df = df[df["item"] == item].copy()
    if item_df.empty:
        return pd.Series(dtype=float)

    if "event_time" in item_df.columns:
        item_df["event_time"] = pd.to_datetime(item_df["event_time"], errors="coerce")
    if "timestamp" in item_df.columns:
        item_df["timestamp"] = pd.to_datetime(item_df["timestamp"], errors="coerce")

    item_df["observed_time"] = item_df["event_time"].fillna(item_df["timestamp"])
    item_df = item_df.dropna(subset=["observed_time"])

    daily = (
        item_df.groupby(item_df["observed_time"].dt.floor("D"))["quantity"]
        .sum()
        .sort_index()
        .asfreq("D", fill_value=0.0)
    )
    return daily.astype(float)


def _train_autoregressive_model(series: pd.Series, lags: int = 7) -> tuple[RandomForestRegressor, np.ndarray]:
    values = series.to_numpy(dtype=float)
    x_train = []
    y_train = []

    for idx in range(lags, len(values)):
        x_train.append(values[idx - lags : idx])
        y_train.append(values[idx])

    model = RandomForestRegressor(n_estimators=250, random_state=42)
    model.fit(np.array(x_train), np.array(y_train))
    return model, values[-lags:]


def _naive_seasonal_forecast(values: np.ndarray, horizon: int, seasonality: int = 7) -> np.ndarray:
    if len(values) == 0:
        return np.zeros(horizon, dtype=float)

    seasonal = min(seasonality, len(values))
    tail = values[-seasonal:]
    return np.array([float(tail[i % seasonal]) for i in range(horizon)], dtype=float)


def _moving_average_forecast(values: np.ndarray, horizon: int, window: int = 7) -> np.ndarray:
    if len(values) == 0:
        return np.zeros(horizon, dtype=float)

    history = values.astype(float).tolist()
    preds: list[float] = []
    for _ in range(horizon):
        active_window = history[-window:] if len(history) >= window else history
        next_value = float(np.mean(active_window)) if active_window else 0.0
        preds.append(max(next_value, 0.0))
        history.append(next_value)
    return np.array(preds, dtype=float)


def _random_forest_forecast(values: np.ndarray, horizon: int, lags: int = 7) -> np.ndarray:
    if len(values) == 0:
        return np.zeros(horizon, dtype=float)
    if len(values) <= lags:
        return _naive_seasonal_forecast(values, horizon, seasonality=lags)

    series = pd.Series(values, index=pd.date_range("2000-01-01", periods=len(values), freq="D"))
    model, last_window = _train_autoregressive_model(series, lags=lags)
    rolling = last_window.copy()
    preds: list[float] = []
    for _ in range(horizon):
        next_value = float(model.predict(rolling.reshape(1, -1))[0])
        next_value = max(next_value, 0.0)
        preds.append(next_value)
        rolling = np.roll(rolling, -1)
        rolling[-1] = next_value
    return np.array(preds, dtype=float)


def _forecast_values(values: np.ndarray, horizon: int, model: str) -> np.ndarray:
    if model == "naive":
        return _naive_seasonal_forecast(values, horizon)
    if model == "moving_average":
        return _moving_average_forecast(values, horizon)
    if model == "random_forest":
        return _random_forest_forecast(values, horizon)
    raise ValueError(f"Unsupported model: {model}")


def _residual_std(values: np.ndarray, model: str, lags: int = 7) -> float:
    if len(values) < 3:
        return float(np.std(values)) if len(values) else 1.0

    residuals: list[float] = []

    if model == "naive":
        seasonal = min(lags, len(values) - 1)
        for idx in range(seasonal, len(values)):
            residuals.append(float(values[idx] - values[idx - seasonal]))
    elif model == "moving_average":
        window = min(lags, len(values) - 1)
        for idx in range(1, len(values)):
            start = max(0, idx - window)
            baseline = float(np.mean(values[start:idx]))
            residuals.append(float(values[idx] - baseline))
    elif model == "random_forest":
        if len(values) > lags:
            x_train = []
            y_train = []
            for idx in range(lags, len(values)):
                x_train.append(values[idx - lags : idx])
                y_train.append(values[idx])
            model_rf = RandomForestRegressor(n_estimators=250, random_state=42)
            model_rf.fit(np.array(x_train), np.array(y_train))
            fitted = model_rf.predict(np.array(x_train))
            residuals = (np.array(y_train) - fitted).astype(float).tolist()

    if not residuals:
        fallback_std = float(np.std(values))
        return fallback_std if fallback_std > 0 else 1.0

    sigma = float(np.std(np.array(residuals), ddof=1)) if len(residuals) > 1 else float(abs(residuals[0]))
    return sigma if sigma > 0 else 1.0


def _select_model(values: np.ndarray) -> str:
    candidates = ["naive", "moving_average"]
    if len(values) >= 14:
        candidates.append("random_forest")

    if len(values) < 6:
        return "naive"

    validation_horizon = min(7, max(1, len(values) // 3))
    if len(values) <= validation_horizon + 2:
        return "naive"

    train = values[:-validation_horizon]
    actual = values[-validation_horizon:]
    best_model = "naive"
    best_mae = float("inf")

    for candidate in candidates:
        try:
            preds = _forecast_values(train, validation_horizon, candidate)
            mae = float(np.mean(np.abs(actual - preds)))
            if mae < best_mae:
                best_mae = mae
                best_model = candidate
        except Exception:
            continue

    return best_model


def forecast_next_days(
    series: pd.Series,
    horizon: int = 7,
    model: str = "auto",
    interval_level: float = 0.9,
) -> pd.DataFrame:
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if series.empty:
        raise ValueError("series must contain at least one observation")
    if not 0.5 <= interval_level < 1.0:
        raise ValueError("interval_level must be between 0.5 and 1.0")

    if model not in {"auto", "naive", "moving_average", "random_forest"}:
        raise ValueError("model must be one of: auto, naive, moving_average, random_forest")

    series = series.astype(float)
    values = series.to_numpy(dtype=float)
    chosen_model = _select_model(values) if model == "auto" else model

    preds = _forecast_values(values, horizon, chosen_model)
    preds = np.maximum(preds, 0.0)

    sigma = _residual_std(values, chosen_model)
    z = NormalDist().inv_cdf((1.0 + interval_level) / 2.0)
    step_scaler = np.sqrt(np.arange(1, horizon + 1, dtype=float))
    band = z * sigma * step_scaler
    lower = np.maximum(preds - band, 0.0)
    upper = preds + band

    forecast_start = series.index.max() + pd.Timedelta(days=1)
    forecast_dates = pd.date_range(start=forecast_start, periods=horizon, freq="D")
    xai_explanation = explain_forecast(
        item="selected_item",
        series=series,
        predictions=np.array(preds, dtype=float),
        model=chosen_model,
        horizon=horizon,
    )

    return pd.DataFrame(
        {
            "date": forecast_dates,
            "prediction": np.array(preds).round(3),
            "lower_bound": np.array(lower).round(3),
            "upper_bound": np.array(upper).round(3),
            "model": [chosen_model] * horizon,
            "xai_explanation": [xai_explanation] * horizon,
        }
    )


def detect_peak_ordering_windows(df: pd.DataFrame) -> dict[str, object]:
    if df.empty:
        return {
            "peak_hour": None,
            "peak_weekday": None,
            "hourly_demand": {},
            "weekday_demand": {},
        }

    local_df = df.copy()
    local_df["event_time"] = pd.to_datetime(local_df.get("event_time"), errors="coerce")
    local_df["timestamp"] = pd.to_datetime(local_df.get("timestamp"), errors="coerce")
    local_df["observed_time"] = local_df["event_time"].fillna(local_df["timestamp"])
    local_df = local_df.dropna(subset=["observed_time"])

    if local_df.empty:
        return {
            "peak_hour": None,
            "peak_weekday": None,
            "hourly_demand": {},
            "weekday_demand": {},
        }

    hourly = (
        local_df.groupby(local_df["observed_time"].dt.hour)["quantity"].sum().sort_values(ascending=False)
    )
    weekday = (
        local_df.groupby(local_df["observed_time"].dt.day_name())["quantity"]
        .sum()
        .sort_values(ascending=False)
    )

    peak_hour = int(hourly.index[0]) if not hourly.empty else None
    peak_weekday = str(weekday.index[0]) if not weekday.empty else None

    return {
        "peak_hour": peak_hour,
        "peak_weekday": peak_weekday,
        "hourly_demand": {int(k): float(v) for k, v in hourly.to_dict().items()},
        "weekday_demand": {str(k): float(v) for k, v in weekday.to_dict().items()},
    }
