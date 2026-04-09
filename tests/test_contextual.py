import pandas as pd

from chat2stock.contextual import explain_context_signals, forecast_with_context, load_context_data


def test_load_context_data_parses_required_columns(tmp_path) -> None:
    context_file = tmp_path / "context.csv"
    context_file.write_text(
        "date,exam_flag,temp_c\n"
        "2026-04-01,1,26\n"
        "2026-04-02,0,25\n",
        encoding="utf-8",
    )
    df = load_context_data(str(context_file))
    assert "holiday_flag" in df.columns
    assert len(df) == 2


def test_forecast_with_context_returns_prediction_frame() -> None:
    idx = pd.date_range("2026-03-20", periods=12, freq="D")
    series = pd.Series([4, 5, 3, 6, 5, 7, 8, 5, 6, 7, 8, 9], index=idx)
    context = pd.DataFrame(
        {
            "date": pd.date_range("2026-03-20", periods=20, freq="D"),
            "exam_flag": [0] * 20,
            "holiday_flag": [0] * 20,
            "festival_flag": [0] * 20,
            "temp_c": [27] * 20,
            "rain_mm": [0] * 20,
        }
    )
    out = forecast_with_context(series, context, horizon=4, interval_level=0.9, item="tea")
    assert len(out) == 4
    assert set(out.columns) == {
        "date",
        "prediction",
        "lower_bound",
        "upper_bound",
        "model",
        "xai_explanation",
    }


def test_explain_context_signals_detects_exam_or_festival() -> None:
    context = pd.DataFrame(
        {
            "date": pd.date_range("2026-04-01", periods=3, freq="D"),
            "exam_flag": [1, 0, 0],
            "holiday_flag": [0, 0, 0],
            "festival_flag": [0, 1, 0],
            "temp_c": [30, 28, 26],
            "rain_mm": [0, 0, 0],
        }
    )
    notes = explain_context_signals(context, horizon=3)
    assert len(notes) >= 1
