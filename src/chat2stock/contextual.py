from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .xai import explain_forecast


CONTEXT_COLUMNS = {
    "exam_flag": 0.0,
    "holiday_flag": 0.0,
    "festival_flag": 0.0,
    "temp_c": 0.0,
    "rain_mm": 0.0,
}


def load_context_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "date" not in df.columns:
        raise ValueError("Context file must include a 'date' column")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["date"] = df["date"].dt.floor("D")

    for column, default in CONTEXT_COLUMNS.items():
        if column not in df.columns:
            df[column] = default

    return df[["date", *CONTEXT_COLUMNS.keys()]].copy()


def _prepare_training_frame(demand_series: pd.Series, context_df: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame({"date": demand_series.index, "demand": demand_series.values})
    frame["date"] = pd.to_datetime(frame["date"]).dt.floor("D")
    merged = frame.merge(context_df, on="date", how="left")

    for column, default in CONTEXT_COLUMNS.items():
        merged[column] = pd.to_numeric(merged[column], errors="coerce").fillna(default)

    merged["lag_1"] = merged["demand"].shift(1)
    merged["lag_7"] = merged["demand"].shift(7)
    merged["dow"] = merged["date"].dt.dayofweek
    merged["is_weekend"] = merged["dow"].isin([5, 6]).astype(float)

    return merged


def _heuristic_context_forecast(
    series: pd.Series,
    context_df: pd.DataFrame,
    horizon: int,
    interval_level: float,
    item: str,
) -> pd.DataFrame:
    values = series.astype(float).to_numpy()
    base = float(np.mean(values[-7:])) if len(values) >= 7 else float(np.mean(values))
    base = max(base, 0.0)

    forecast_start = pd.to_datetime(series.index.max()) + pd.Timedelta(days=1)
    future_dates = pd.date_range(forecast_start, periods=horizon, freq="D")

    local_context = context_df.copy()
    local_context["date"] = pd.to_datetime(local_context["date"]).dt.floor("D")
    local_context = local_context.set_index("date")

    preds: list[float] = []
    for date in future_dates:
        if date in local_context.index:
            row = local_context.loc[date]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            exam_boost = 0.16 * float(row.get("exam_flag", 0.0))
            holiday_boost = 0.09 * float(row.get("holiday_flag", 0.0))
            festival_boost = 0.14 * float(row.get("festival_flag", 0.0))
            temp = float(row.get("temp_c", 0.0))
        else:
            exam_boost = holiday_boost = festival_boost = 0.0
            temp = 0.0

        cooling_boost = 0.0
        if temp and temp <= 26:
            cooling_boost = 0.08

        multiplier = 1.0 + exam_boost + holiday_boost + festival_boost + cooling_boost
        preds.append(max(base * multiplier, 0.0))

    sigma = float(np.std(values, ddof=1)) if len(values) > 1 else max(base * 0.2, 1.0)
    sigma = sigma if sigma > 0 else max(base * 0.15, 1.0)
    z = NormalDist().inv_cdf((1.0 + interval_level) / 2.0)
    step_scaler = np.sqrt(np.arange(1, horizon + 1, dtype=float))
    band = z * sigma * step_scaler
    pred_array = np.array(preds, dtype=float)
    drivers = []
    if float(local_context["exam_flag"].sum()) > 0:
        drivers.append("exam schedule")
    if float(local_context["festival_flag"].sum()) > 0:
        drivers.append("festival activity")
    if float(local_context["holiday_flag"].sum()) > 0:
        drivers.append("holiday pattern")
    xai_explanation = explain_forecast(
        item=item,
        series=series,
        predictions=pred_array,
        model="context_heuristic",
        horizon=horizon,
        external_drivers=drivers,
    )

    return pd.DataFrame(
        {
            "date": future_dates,
            "prediction": pred_array.round(3),
            "lower_bound": np.maximum(pred_array - band, 0.0).round(3),
            "upper_bound": (pred_array + band).round(3),
            "model": ["context_heuristic"] * horizon,
            "xai_explanation": [xai_explanation] * horizon,
        }
    )


def forecast_with_context(
    demand_series: pd.Series,
    context_df: pd.DataFrame,
    horizon: int = 7,
    interval_level: float = 0.9,
    item: str = "selected_item",
) -> pd.DataFrame:
    if demand_series.empty:
        raise ValueError("demand series cannot be empty")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if not 0.5 <= interval_level < 1.0:
        raise ValueError("interval_level must be between 0.5 and 1.0")

    series = demand_series.astype(float)
    prepared = _prepare_training_frame(series, context_df)

    feature_columns = [
        "lag_1",
        "lag_7",
        "dow",
        "is_weekend",
        "exam_flag",
        "holiday_flag",
        "festival_flag",
        "temp_c",
        "rain_mm",
    ]

    train_df = prepared.dropna(subset=["lag_1", "lag_7", "demand"])
    if train_df.empty:
        return _heuristic_context_forecast(series, context_df, horizon, interval_level, item=item)

    model = RandomForestRegressor(n_estimators=350, random_state=42)
    x_train = train_df[feature_columns].astype(float)
    y_train = train_df["demand"].astype(float)
    model.fit(x_train, y_train)

    fitted = model.predict(x_train)
    residuals = y_train.to_numpy(dtype=float) - fitted
    sigma = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else float(abs(residuals[0]))
    sigma = sigma if sigma > 0 else 1.0

    forecast_start = pd.to_datetime(series.index.max()) + pd.Timedelta(days=1)
    future_dates = pd.date_range(forecast_start, periods=horizon, freq="D")

    context_indexed = context_df.copy()
    context_indexed["date"] = pd.to_datetime(context_indexed["date"]).dt.floor("D")
    context_indexed = context_indexed.set_index("date")

    history = series.to_numpy(dtype=float).tolist()
    preds: list[float] = []
    for date in future_dates:
        ctx_values = {}
        if date in context_indexed.index:
            row = context_indexed.loc[date]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            for col, default in CONTEXT_COLUMNS.items():
                ctx_values[col] = float(row.get(col, default))
        else:
            ctx_values = {col: default for col, default in CONTEXT_COLUMNS.items()}

        features = {
            "lag_1": float(history[-1]),
            "lag_7": float(history[-7]) if len(history) >= 7 else float(np.mean(history)),
            "dow": float(date.dayofweek),
            "is_weekend": 1.0 if date.dayofweek in (5, 6) else 0.0,
            **ctx_values,
        }

        pred = float(model.predict(pd.DataFrame([features])[feature_columns])[0])
        pred = max(pred, 0.0)
        preds.append(pred)
        history.append(pred)

    z = NormalDist().inv_cdf((1.0 + interval_level) / 2.0)
    step_scaler = np.sqrt(np.arange(1, horizon + 1, dtype=float))
    band = z * sigma * step_scaler
    pred_array = np.array(preds, dtype=float)
    drivers = []
    if float(context_df["exam_flag"].sum()) > 0:
        drivers.append("exam schedule")
    if float(context_df["festival_flag"].sum()) > 0:
        drivers.append("festival activity")
    if float(context_df["holiday_flag"].sum()) > 0:
        drivers.append("holiday pattern")
    if float(context_df["rain_mm"].tail(min(3, len(context_df))).mean()) >= 2.0:
        drivers.append("rain forecast")
    xai_explanation = explain_forecast(
        item=item,
        series=series,
        predictions=pred_array,
        model="context_random_forest",
        horizon=horizon,
        external_drivers=drivers,
    )

    return pd.DataFrame(
        {
            "date": future_dates,
            "prediction": pred_array.round(3),
            "lower_bound": np.maximum(pred_array - band, 0.0).round(3),
            "upper_bound": (pred_array + band).round(3),
            "model": ["context_random_forest"] * horizon,
            "xai_explanation": [xai_explanation] * horizon,
        }
    )


def explain_context_signals(context_df: pd.DataFrame, horizon: int = 7) -> list[str]:
    if context_df.empty:
        return ["No external context rows provided."]

    local = context_df.copy()
    local["date"] = pd.to_datetime(local["date"], errors="coerce")
    local = local.dropna(subset=["date"]).sort_values("date")
    if local.empty:
        return ["No valid date entries found in context file."]

    window = local.head(horizon)
    messages: list[str] = []

    if window["exam_flag"].sum() > 0:
        messages.append("Exam-period demand pressure is expected in the next horizon.")
    if window["festival_flag"].sum() > 0:
        messages.append("Festival activity may increase walk-in and evening beverage demand.")
    if window["holiday_flag"].sum() > 0:
        messages.append("Holiday flags indicate potential weekend-like purchasing behavior.")

    if "temp_c" in window.columns and not window["temp_c"].isna().all():
        temp_trend = window["temp_c"].iloc[-1] - window["temp_c"].iloc[0]
        if temp_trend <= -2:
            messages.append("Cooling weather trend detected; warm beverage orders may rise.")
        elif temp_trend >= 2:
            messages.append("Warming weather trend detected; cold beverage demand may rise.")

    return messages or ["No dominant external driver was detected for the selected horizon."]
