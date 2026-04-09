from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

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

PACKAGE_DIR = Path(__file__).resolve().parent
WEB_DIR = PACKAGE_DIR / "web"
TEMPLATES = Jinja2Templates(directory=str(WEB_DIR / "templates"))


def _save_upload(file: UploadFile, allowed_suffixes: set[str]) -> Path:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed_suffixes:
        extensions = ", ".join(sorted(allowed_suffixes))
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Use: {extensions}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        content = file.file.read()
        temp.write(content)
        return Path(temp.name)


def create_app() -> FastAPI:
    app = FastAPI(title="Chat2Stock API", version="0.2.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        return TEMPLATES.TemplateResponse(request=request, name="index.html", context={"title": "Chat2Stock"})

    @app.post("/api/analyze")
    async def analyze(
        file: UploadFile = File(...),
        item: str = Form(""),
        horizon: int = Form(7),
        model: str = Form("auto"),
        interval_level: float = Form(0.9),
    ) -> dict[str, object]:
        temp_path: Path | None = None
        try:
            temp_path = _save_upload(file, allowed_suffixes={".jsonl", ".csv"})
            messages = load_messages(temp_path)
            structured = process_messages(messages)
            if structured.empty:
                raise HTTPException(status_code=400, detail="No order entities were extracted from the file")

            peaks = detect_peak_ordering_windows(structured)
            summary = demand_summary(structured)

            target_item = (item or "").strip().lower()
            if not target_item:
                ranked = structured.groupby("item")["quantity"].sum().sort_values(ascending=False)
                target_item = str(ranked.index[0]) if not ranked.empty else ""

            if not target_item:
                raise HTTPException(status_code=400, detail="Could not identify an item for forecasting")

            series = build_daily_item_demand(structured, target_item)
            if series.empty:
                raise HTTPException(status_code=400, detail=f"No demand history for item: {target_item}")

            forecast = forecast_next_days(
                series,
                horizon=horizon,
                model=model,
                interval_level=interval_level,
            )
            selected_model = str(forecast["model"].iloc[0])
            xai_explanation = explain_forecast(
                item=target_item,
                series=series,
                predictions=forecast["prediction"].to_numpy(dtype=float),
                model=selected_model,
                horizon=horizon,
            )
            forecast["xai_explanation"] = xai_explanation
            return {
                "item": target_item,
                "rows_processed": len(messages),
                "rows_extracted": len(structured),
                "summary": summary,
                "peaks": peaks,
                "forecast": forecast.to_dict(orient="records"),
                "xai_explanation": xai_explanation,
                "structured_preview": structured.head(50).to_dict(orient="records"),
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink(missing_ok=True)

    @app.post("/api/benchmark")
    async def benchmark(
        raw_file: UploadFile = File(...),
        ground_truth_file: UploadFile = File(...),
        item: str = Form(""),
        horizon: int = Form(7),
        model: str = Form("auto"),
        interval_level: float = Form(0.9),
    ) -> dict[str, object]:
        raw_path: Path | None = None
        gt_path: Path | None = None
        try:
            raw_path = _save_upload(raw_file, allowed_suffixes={".jsonl", ".csv"})
            gt_path = _save_upload(ground_truth_file, allowed_suffixes={".csv"})

            messages = load_messages(raw_path)
            truth_df = pd.read_csv(gt_path)
            result = run_full_benchmark(
                messages,
                truth_df,
                item=item or None,
                horizon=horizon,
                model=model,
                interval_level=interval_level,
            )
            return result
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Benchmark failed: {exc}") from exc
        finally:
            if raw_path and raw_path.exists():
                raw_path.unlink(missing_ok=True)
            if gt_path and gt_path.exists():
                gt_path.unlink(missing_ok=True)

    @app.post("/api/ocr-analyze")
    async def ocr_analyze(
        image: UploadFile = File(...),
        item: str = Form(""),
        horizon: int = Form(7),
        languages: str = Form("eng"),
    ) -> dict[str, object]:
        temp_path: Path | None = None
        try:
            temp_path = _save_upload(image, allowed_suffixes={".png", ".jpg", ".jpeg", ".webp"})
            structured, raw_text = extract_structured_from_bill_image(temp_path, languages=languages)
            if structured.empty:
                raise HTTPException(status_code=400, detail="OCR completed but no items were extracted")

            target_item = (item or "").strip().lower()
            if not target_item:
                ranked = structured.groupby("item")["quantity"].sum().sort_values(ascending=False)
                target_item = str(ranked.index[0]) if not ranked.empty else ""

            forecast_payload = []
            if target_item:
                series = build_daily_item_demand(structured, target_item)
                if not series.empty:
                    forecast_payload = forecast_next_days(series, horizon=horizon).to_dict(orient="records")

            return {
                "ocr_text": raw_text,
                "rows_extracted": int(len(structured)),
                "item": target_item,
                "forecast": forecast_payload,
                "structured_preview": structured.to_dict(orient="records"),
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"OCR analyze failed: {exc}") from exc
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink(missing_ok=True)

    @app.post("/api/context-forecast")
    async def context_forecast(
        structured_file: UploadFile = File(...),
        context_file: UploadFile = File(...),
        item: str = Form(...),
        horizon: int = Form(7),
        interval_level: float = Form(0.9),
    ) -> dict[str, object]:
        structured_path: Path | None = None
        context_path: Path | None = None
        try:
            structured_path = _save_upload(structured_file, allowed_suffixes={".csv"})
            context_path = _save_upload(context_file, allowed_suffixes={".csv"})

            df = pd.read_csv(structured_path)
            series = build_daily_item_demand(df, item=item)
            if series.empty:
                raise HTTPException(status_code=400, detail=f"No demand history for item: {item}")

            context_df = load_context_data(str(context_path))
            forecast_df = forecast_with_context(
                series,
                context_df,
                horizon=horizon,
                interval_level=interval_level,
                item=item,
            )
            drivers = explain_context_signals(context_df, horizon=horizon)

            return {
                "item": item,
                "forecast": forecast_df.to_dict(orient="records"),
                "drivers": drivers,
                "xai_explanation": str(forecast_df["xai_explanation"].iloc[0]),
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Context forecast failed: {exc}") from exc
        finally:
            if structured_path and structured_path.exists():
                structured_path.unlink(missing_ok=True)
            if context_path and context_path.exists():
                context_path.unlink(missing_ok=True)

    @app.post("/api/sentiment")
    async def sentiment(file: UploadFile = File(...)) -> dict[str, object]:
        temp_path: Path | None = None
        try:
            temp_path = _save_upload(file, allowed_suffixes={".jsonl", ".csv"})
            messages = load_messages(temp_path)
            rows = []
            for message in messages:
                rows.append(
                    {
                        "message_id": message.message_id,
                        "source": message.source,
                        "text": message.text,
                    }
                )
            sentiment_df = analyze_feedback_frame(pd.DataFrame.from_records(rows), text_column="text")
            high_priority = sentiment_df[sentiment_df["priority"] == "high"]
            return {
                "rows_processed": int(len(sentiment_df)),
                "high_priority_count": int(len(high_priority)),
                "results": sentiment_df.to_dict(orient="records"),
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Sentiment analysis failed: {exc}") from exc
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink(missing_ok=True)

    @app.post("/api/private-insight")
    async def private_insight(
        structured_file: UploadFile = File(...),
        context_note: str = Form(""),
        gguf_model: str = Form(""),
    ) -> dict[str, str]:
        temp_path: Path | None = None
        try:
            temp_path = _save_upload(structured_file, allowed_suffixes={".csv"})
            df = pd.read_csv(temp_path)
            config = LocalInferenceConfig(model_path=gguf_model) if gguf_model else None
            return generate_private_insight(df, context_note=context_note, config=config)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Private insight failed: {exc}") from exc
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink(missing_ok=True)

    @app.post("/api/linguistics")
    async def linguistics(file: UploadFile = File(...)) -> dict[str, object]:
        temp_path: Path | None = None
        try:
            temp_path = _save_upload(file, allowed_suffixes={".jsonl", ".csv"})
            messages = load_messages(temp_path)
            rows = []
            for message in messages:
                rows.append(
                    {
                        "message_id": message.message_id,
                        "source": message.source,
                        "text": message.text,
                    }
                )
            analysis = analyze_message_frame(pd.DataFrame.from_records(rows), text_column="text")
            return {
                "rows_processed": int(len(analysis)),
                "results": analysis.to_dict(orient="records"),
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Linguistics analysis failed: {exc}") from exc
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink(missing_ok=True)

    @app.post("/api/agentic-procurement")
    async def agentic_procurement(
        structured_file: UploadFile = File(...),
        inventory_file: UploadFile = File(...),
        horizon: int = Form(7),
    ) -> dict[str, object]:
        structured_path: Path | None = None
        inventory_path: Path | None = None
        try:
            structured_path = _save_upload(structured_file, allowed_suffixes={".csv"})
            inventory_path = _save_upload(inventory_file, allowed_suffixes={".csv"})

            structured_df = pd.read_csv(structured_path)
            inventory_df = load_inventory_data(str(inventory_path))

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
                raise HTTPException(status_code=400, detail="No forecastable items available for procurement")

            plan = build_procurement_plan(
                structured_df,
                pd.DataFrame.from_records(forecast_rows),
                inventory_df,
            )
            xai_summary = str(plan[0].get("xai_explanation", "")) if plan else "No procurement action needed"
            return {"actions": plan, "action_count": len(plan), "xai_explanation": xai_summary}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Agentic procurement failed: {exc}") from exc
        finally:
            if structured_path and structured_path.exists():
                structured_path.unlink(missing_ok=True)
            if inventory_path and inventory_path.exists():
                inventory_path.unlink(missing_ok=True)

    @app.post("/api/combo-pricing")
    async def combo_pricing(
        structured_file: UploadFile = File(...),
        sentiment_file: UploadFile = File(...),
        context_file: UploadFile = File(...),
    ) -> dict[str, object]:
        structured_path: Path | None = None
        sentiment_path: Path | None = None
        context_path: Path | None = None
        try:
            structured_path = _save_upload(structured_file, allowed_suffixes={".csv"})
            sentiment_path = _save_upload(sentiment_file, allowed_suffixes={".csv"})
            context_path = _save_upload(context_file, allowed_suffixes={".csv"})

            structured_df = pd.read_csv(structured_path)
            sentiment_df = pd.read_csv(sentiment_path)
            context_df = load_context_data(str(context_path))
            offer = generate_combo_offer(structured_df, sentiment_df, context_df)
            return offer
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Combo pricing failed: {exc}") from exc
        finally:
            if structured_path and structured_path.exists():
                structured_path.unlink(missing_ok=True)
            if sentiment_path and sentiment_path.exists():
                sentiment_path.unlink(missing_ok=True)
            if context_path and context_path.exists():
                context_path.unlink(missing_ok=True)

    @app.post("/api/live-testbed")
    async def live_testbed(
        message_file: UploadFile = File(...),
        inventory_file: UploadFile = File(...),
        context_file: UploadFile = File(...),
        step_size: int = Form(2),
        horizon: int = Form(7),
    ) -> dict[str, object]:
        msg_path: Path | None = None
        inv_path: Path | None = None
        ctx_path: Path | None = None
        try:
            msg_path = _save_upload(message_file, allowed_suffixes={".jsonl", ".csv"})
            inv_path = _save_upload(inventory_file, allowed_suffixes={".csv"})
            ctx_path = _save_upload(context_file, allowed_suffixes={".csv"})
            report = run_live_testbed(
                message_file=str(msg_path),
                inventory_file=str(inv_path),
                context_file=str(ctx_path),
                step_size=step_size,
                horizon=horizon,
            )
            return report
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Live testbed failed: {exc}") from exc
        finally:
            if msg_path and msg_path.exists():
                msg_path.unlink(missing_ok=True)
            if inv_path and inv_path.exists():
                inv_path.unlink(missing_ok=True)
            if ctx_path and ctx_path.exists():
                ctx_path.unlink(missing_ok=True)

    return app


app = create_app()


def run() -> None:
    import uvicorn

    uvicorn.run("chat2stock.api:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    run()
