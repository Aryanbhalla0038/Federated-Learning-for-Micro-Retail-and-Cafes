from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer

from .analytics import demand_summary
from .contextual import explain_context_signals, forecast_with_context, load_context_data
from .evaluation import run_full_benchmark
from .forecasting import build_daily_item_demand, detect_peak_ordering_windows, forecast_next_days
from .ingestion import load_messages
from .linguistics import analyze_message_frame
from .ocr import extract_structured_from_bill_image
from .ondevice import LocalInferenceConfig, generate_private_insight
from .pipeline import process_messages
from .pricing import generate_combo_offer
from .procurement import build_procurement_plan, load_inventory_data
from .sentiment import analyze_feedback_frame
from .testbed import run_live_testbed
from .xai import explain_forecast

app = typer.Typer(help="Convert informal business text to forecast-ready analytics.")


@app.command()
def extract(
    input: Path = typer.Option(..., "--input", help="Path to input JSONL message stream."),
    output: Path = typer.Option(..., "--output", help="Path to save structured CSV."),
) -> None:
    """Extract structured order events from informal text JSONL."""
    try:
        messages = load_messages(input)
        structured = process_messages(messages)
        output.parent.mkdir(parents=True, exist_ok=True)
        structured.to_csv(output, index=False)
        typer.echo(f"Extracted {len(structured)} rows to {output}")
    except Exception as exc:
        typer.echo(f"Extraction failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def forecast(
    structured: Path = typer.Option(..., "--structured", help="Path to extracted CSV."),
    item: str = typer.Option(..., "--item", help="Target item name for forecasting."),
    horizon: int = typer.Option(7, "--horizon", help="Number of days to forecast."),
    model: str = typer.Option(
        "auto",
        "--model",
        help="Forecast model: auto, naive, moving_average, random_forest.",
    ),
    interval_level: float = typer.Option(
        0.9,
        "--interval-level",
        help="Prediction interval confidence level (0.5 to <1.0).",
    ),
    output: Path = typer.Option(..., "--output", help="Path to save forecast CSV."),
) -> None:
    """Forecast future daily demand for a selected item."""
    try:
        df = pd.read_csv(structured)
        series = build_daily_item_demand(df, item=item)
        if series.empty:
            typer.echo(f"No demand history found for item: {item}", err=True)
            raise typer.Exit(code=1)
        future = forecast_next_days(
            series,
            horizon=horizon,
            model=model,
            interval_level=interval_level,
        )
        selected_model = str(future["model"].iloc[0])
        xai_explanation = explain_forecast(
            item=item,
            series=series,
            predictions=future["prediction"].to_numpy(dtype=float),
            model=selected_model,
            horizon=horizon,
        )
        future["xai_explanation"] = xai_explanation
        output.parent.mkdir(parents=True, exist_ok=True)
        future.to_csv(output, index=False)
        typer.echo(
            f"Saved {horizon}-day forecast for '{item}' to {output} (model={selected_model}, interval={interval_level})"
        )
        typer.echo("XAI: " + xai_explanation)
    except typer.Exit:
        raise
    except Exception as exc:
        typer.echo(f"Forecast failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def peaks(
    structured: Path = typer.Option(..., "--structured", help="Path to extracted CSV.")
) -> None:
    """Report peak ordering windows and demand summary."""
    try:
        df = pd.read_csv(structured)
        peaks_report = detect_peak_ordering_windows(df)
        summary = demand_summary(df)
        typer.echo(json.dumps({"peaks": peaks_report, "summary": summary}, indent=2))
    except Exception as exc:
        typer.echo(f"Peak analysis failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def benchmark(
    input: Path = typer.Option(..., "--input", help="Path to raw input messages (.jsonl or .csv)."),
    ground_truth: Path = typer.Option(..., "--ground-truth", help="CSV with message_id,item,quantity."),
    item: str = typer.Option("", "--item", help="Item for forecast backtesting. Defaults to top item."),
    horizon: int = typer.Option(7, "--horizon", help="Backtest holdout horizon in days."),
    model: str = typer.Option(
        "auto",
        "--model",
        help="Forecast model for backtest: auto, naive, moving_average, random_forest.",
    ),
    interval_level: float = typer.Option(
        0.9,
        "--interval-level",
        help="Prediction interval confidence level (0.5 to <1.0).",
    ),
    output: Path | None = typer.Option(None, "--output", help="Optional JSON output path."),
) -> None:
    """Benchmark extraction quality and forecast backtest metrics."""
    try:
        messages = load_messages(input)
        truth_df = pd.read_csv(ground_truth)
        result = run_full_benchmark(
            messages,
            truth_df,
            item=item or None,
            horizon=horizon,
            model=model,
            interval_level=interval_level,
        )
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2), encoding="utf-8")
            typer.echo(f"Benchmark saved to {output}")
        typer.echo(json.dumps(result, indent=2))
    except Exception as exc:
        typer.echo(f"Benchmark failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("ocr-extract")
def ocr_extract(
    image: Path = typer.Option(..., "--image", help="Path to kacha-bill image."),
    output: Path = typer.Option(..., "--output", help="Output CSV path for structured rows."),
    languages: str = typer.Option("eng", "--languages", help="Tesseract language code, e.g. eng or eng+pan."),
    message_id: str = typer.Option("ocr-bill-1", "--message-id", help="Message id tag for OCR row source."),
) -> None:
    """Extract structured rows from a kacha-bill image using OCR + NLP."""
    try:
        structured, raw_text = extract_structured_from_bill_image(
            image_path=image,
            languages=languages,
            message_id=message_id,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        structured.to_csv(output, index=False)
        typer.echo(f"OCR text: {raw_text[:240].replace(chr(10), ' ')}")
        typer.echo(f"Saved OCR structured rows ({len(structured)}) to {output}")
    except Exception as exc:
        typer.echo(f"OCR extraction failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("context-forecast")
def context_forecast(
    structured: Path = typer.Option(..., "--structured", help="Path to structured CSV with extracted rows."),
    context: Path = typer.Option(..., "--context", help="Path to external context CSV with date column."),
    item: str = typer.Option(..., "--item", help="Target item for contextual forecast."),
    horizon: int = typer.Option(7, "--horizon", help="Forecast horizon in days."),
    interval_level: float = typer.Option(0.9, "--interval-level", help="Confidence level for prediction interval."),
    output: Path = typer.Option(..., "--output", help="Output CSV path."),
) -> None:
    """Forecast demand using external context (exam, weather, festivals, holidays)."""
    try:
        structured_df = pd.read_csv(structured)
        series = build_daily_item_demand(structured_df, item=item)
        if series.empty:
            typer.echo(f"No demand history found for item: {item}", err=True)
            raise typer.Exit(code=1)

        context_df = load_context_data(str(context))
        result = forecast_with_context(
            series,
            context_df,
            horizon=horizon,
            interval_level=interval_level,
            item=item,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False)

        drivers = explain_context_signals(context_df, horizon=horizon)
        typer.echo(f"Saved contextual forecast to {output}")
        typer.echo("Context drivers: " + " | ".join(drivers))
        typer.echo("XAI: " + str(result["xai_explanation"].iloc[0]))
    except typer.Exit:
        raise
    except Exception as exc:
        typer.echo(f"Context forecast failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("sentiment")
def sentiment(
    input: Path = typer.Option(..., "--input", help="Raw message file (.jsonl or .csv)."),
    output: Path = typer.Option(..., "--output", help="Output CSV for sentiment results."),
) -> None:
    """Run code-mixed sentiment analysis for menu and service optimization."""
    try:
        messages = load_messages(input)
        payload = []
        for message in messages:
            payload.append(
                {
                    "message_id": message.message_id,
                    "source": message.source,
                    "text": message.text,
                    "timestamp": message.timestamp.isoformat() if message.timestamp else None,
                }
            )
        df = pd.DataFrame.from_records(payload)
        result = analyze_feedback_frame(df, text_column="text")
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False)
        typer.echo(f"Saved sentiment report ({len(result)} rows) to {output}")
    except Exception as exc:
        typer.echo(f"Sentiment analysis failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("private-insight")
def private_insight(
    structured: Path = typer.Option(..., "--structured", help="Structured CSV path."),
    context_note: str = typer.Option("", "--context-note", help="Optional local context note."),
    gguf_model: str = typer.Option("", "--gguf-model", help="Optional local GGUF model path for llama.cpp."),
    output: Path | None = typer.Option(None, "--output", help="Optional file to save insight text."),
) -> None:
    """Generate private on-device insight without sending data to cloud services."""
    try:
        df = pd.read_csv(structured)
        config = LocalInferenceConfig(model_path=gguf_model) if gguf_model else None
        result = generate_private_insight(df, context_note=context_note, config=config)
        text = f"[{result['engine']}] {result['message']}"
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(text, encoding="utf-8")
            typer.echo(f"Saved private insight to {output}")
        typer.echo(text)
    except Exception as exc:
        typer.echo(f"Private insight failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("linguistics")
def linguistics(
    input: Path = typer.Option(..., "--input", help="Raw message file (.jsonl or .csv)."),
    output: Path = typer.Option(..., "--output", help="Output CSV for deep linguistic analysis."),
) -> None:
    """Run deep linguistic analysis over informal business communication."""
    try:
        messages = load_messages(input)
        rows = []
        for msg in messages:
            rows.append(
                {
                    "message_id": msg.message_id,
                    "source": msg.source,
                    "text": msg.text,
                }
            )
        analysis = analyze_message_frame(pd.DataFrame.from_records(rows), text_column="text")
        output.parent.mkdir(parents=True, exist_ok=True)
        analysis.to_csv(output, index=False)
        typer.echo(f"Saved linguistic analysis ({len(analysis)} rows) to {output}")
    except Exception as exc:
        typer.echo(f"Linguistic analysis failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("agentic-procure")
def agentic_procure(
    structured: Path = typer.Option(..., "--structured", help="Structured extraction CSV."),
    inventory: Path = typer.Option(..., "--inventory", help="Inventory and supplier CSV."),
    horizon: int = typer.Option(7, "--horizon", help="Forecast horizon for procurement planning."),
    output: Path = typer.Option(..., "--output", help="JSON file for pending procurement actions."),
) -> None:
    """Generate autonomous procurement actions and WhatsApp drafts pending one-tap approval."""
    try:
        structured_df = pd.read_csv(structured)
        inventory_df = load_inventory_data(str(inventory))

        forecast_rows = []
        for row in inventory_df.to_dict(orient="records"):
            item = str(row["item"]).strip().lower()
            series = build_daily_item_demand(structured_df, item=item)
            if series.empty:
                continue
            forecast_df = forecast_next_days(series, horizon=horizon)
            for rec in forecast_df.to_dict(orient="records"):
                forecast_rows.append(
                    {
                        "item": item,
                        "date": rec["date"],
                        "prediction": rec["prediction"],
                    }
                )

        if not forecast_rows:
            typer.echo("No forecastable inventory items found from structured data.", err=True)
            raise typer.Exit(code=1)

        plan = build_procurement_plan(
            structured_df=structured_df,
            forecast_df=pd.DataFrame.from_records(forecast_rows),
            inventory_df=inventory_df,
        )

        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(plan, indent=2, default=str), encoding="utf-8")
        typer.echo(f"Saved procurement plan ({len(plan)} actions) to {output}")
        if plan:
            typer.echo("Preview message: " + str(plan[0].get("whatsapp_message", "")))
            typer.echo("XAI: " + str(plan[0].get("xai_explanation", "")))
    except typer.Exit:
        raise
    except Exception as exc:
        typer.echo(f"Agentic procurement failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("combo-pricing")
def combo_pricing(
    structured: Path = typer.Option(..., "--structured", help="Structured extraction CSV."),
    sentiment_report: Path = typer.Option(..., "--sentiment-report", help="Sentiment report CSV."),
    context: Path = typer.Option(..., "--context", help="Context CSV with weather/calendar signals."),
    output: Path = typer.Option(..., "--output", help="JSON output for combo offer recommendation."),
) -> None:
    """Generate hyper-local dynamic combo pricing and marketing copy."""
    try:
        structured_df = pd.read_csv(structured)
        sentiment_df = pd.read_csv(sentiment_report)
        context_df = load_context_data(str(context))
        offer = generate_combo_offer(structured_df, sentiment_df, context_df)

        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(offer, indent=2, default=str), encoding="utf-8")
        typer.echo(f"Saved combo pricing recommendation to {output}")
        typer.echo("Marketing copy: " + str(offer.get("marketing_copy", "")))
        typer.echo("XAI: " + str(offer.get("xai_explanation", "")))
    except Exception as exc:
        typer.echo(f"Combo pricing failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("live-testbed")
def live_testbed(
    messages: Path = typer.Option(..., "--messages", help="Raw message file (.jsonl or .csv)."),
    inventory: Path = typer.Option(..., "--inventory", help="Inventory CSV."),
    context: Path = typer.Option(..., "--context", help="Context CSV."),
    step_size: int = typer.Option(2, "--step-size", help="Messages processed per simulation cycle."),
    horizon: int = typer.Option(7, "--horizon", help="Forecast horizon for each cycle."),
    output: Path = typer.Option(..., "--output", help="JSON output for simulated live cycles."),
) -> None:
    """Run a live testbed simulation over incremental message batches with XAI summaries."""
    try:
        report = run_live_testbed(
            message_file=str(messages),
            inventory_file=str(inventory),
            context_file=str(context),
            step_size=step_size,
            horizon=horizon,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        typer.echo(f"Saved live testbed report ({len(report.get('cycles', []))} cycles) to {output}")
        cycles = report.get("cycles", [])
        if cycles:
            typer.echo("XAI: " + str(cycles[-1].get("xai_explanation", "")))
    except Exception as exc:
        typer.echo(f"Live testbed failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


def main() -> None:
    app()


if __name__ == "__main__":
    main()
