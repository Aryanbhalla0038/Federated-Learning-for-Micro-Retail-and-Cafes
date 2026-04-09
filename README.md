# Chat2Stock: Predictive Analytics from Informal Business Communication

Chat2Stock is a research-oriented, publishable starter project that converts noisy text from WhatsApp-style orders, digital ledger notes, and informal customer feedback into structured demand data for forecasting.

The system now includes:

- benchmarking for extraction and forecasting quality
- a FastAPI web interface for custom dataset upload and interactive analytics
- multimodal OCR extraction for handwritten kacha bills
- externally-aware contextual forecasting with exam/weather/festival signals
- privacy-preserving on-device insight generation (GGUF/llama.cpp optional)
- code-mixed sentiment analysis for service/menu optimization
- deep linguistic analysis (intent, speech act, urgency, code-mix)
- autonomous agentic procurement drafts for one-tap supplier reorder approval
- hyper-local dynamic combo pricing generation from inventory + sentiment + weather
- explainable AI (XAI) one-sentence reasons for predictions and actions
- live testbed implementation for cycle-based simulation before deployment

## Problem Statement

Micro-enterprises and small cafes often operate without formal POS systems. Their operational history exists in fragmented, high-noise text streams. This project bridges that gap with an NLP-first pipeline:

1. Ingest informal communication
2. Extract entities (item, quantity, time)
3. Build a clean time-series dataset
4. Forecast near-term inventory demand and identify peak ordering windows

## Publishable Angle

This repository demonstrates a reproducible methodology for transforming conversational text into high-fidelity structured demand signals. It supports a publishable paper angle around:

- weak-supervision style entity extraction under noisy text
- conversion of conversational event streams into demand time series
- practical forecasting for low-tech retail operations

See `docs/paper_outline.md` for a manuscript-ready structure.

## Project Structure

```
.
├─ data/
│  ├─ sample_context.csv
│  ├─ sample_feedback.csv
│  ├─ sample_ground_truth.csv
│  ├─ sample_inventory.csv
│  └─ sample_messages.jsonl
├─ docs/
│  └─ paper_outline.md
├─ src/chat2stock/
│  ├─ analytics.py
│  ├─ api.py
│  ├─ cli.py
│  ├─ contextual.py
│  ├─ evaluation.py
│  ├─ forecasting.py
│  ├─ ingestion.py
│  ├─ linguistics.py
│  ├─ nlp.py
│  ├─ ocr.py
│  ├─ ondevice.py
│  ├─ pipeline.py
│  ├─ pricing.py
│  ├─ procurement.py
│  ├─ sentiment.py
│  ├─ testbed.py
│  ├─ xai.py
│  └─ schemas.py
├─ tests/
│  ├─ test_forecasting.py
│  └─ test_nlp_pipeline.py
└─ pyproject.toml
```

## Quickstart

### 1) Install

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -e .[dev]
```

Optional feature extras:

```bash
pip install -e .[dev,ocr]
pip install -e .[dev,edge]
```

### 2) Extract Structured Orders

```bash
chat2stock extract --input data/sample_messages.jsonl --output data/outputs/structured_orders.csv
```

### 3) Forecast an Item

```bash
chat2stock forecast --structured data/outputs/structured_orders.csv --item cappuccino --horizon 7 --model auto --interval-level 0.9 --output data/outputs/cappuccino_forecast.csv
```

### 4) Discover Peak Ordering Patterns

```bash
chat2stock peaks --structured data/outputs/structured_orders.csv
```

### 5) Benchmark Extraction + Forecast Quality

```bash
chat2stock benchmark --input data/sample_messages.jsonl --ground-truth data/sample_ground_truth.csv --item cappuccino --horizon 2 --model auto --interval-level 0.9 --output data/outputs/benchmark.json
```

### 6) Run Web Interface (Windows-friendly)

```bash
chat2stock-api
```

Then open `http://127.0.0.1:8000` and upload your own `.jsonl` or `.csv` file.

### 7) Run Tests

```bash
pytest
```

### 8) OCR from Kacha Bill Image

```bash
chat2stock ocr-extract --image <path_to_bill_image> --languages eng --output data/outputs/ocr_structured.csv
```

### 9) Context-Aware Forecast

```bash
chat2stock context-forecast --structured data/outputs/structured_orders.csv --context data/sample_context.csv --item tea --horizon 7 --interval-level 0.9 --output data/outputs/context_forecast.csv
```

### 10) Code-Mixed Sentiment Report

```bash
chat2stock sentiment --input data/sample_feedback.csv --output data/outputs/sentiment_report.csv
```

### 11) Private On-Device Insight

```bash
chat2stock private-insight --structured data/outputs/structured_orders.csv --context-note "Exam week and cooler weather"
```

### 12) Deep Linguistic Analysis

```bash
chat2stock linguistics --input data/sample_messages.jsonl --output data/outputs/linguistics_report.csv
```

### 13) Agentic Procurement Plan

```bash
chat2stock agentic-procure --structured data/outputs/structured_orders.csv --inventory data/sample_inventory.csv --horizon 7 --output data/outputs/procurement_plan.json
```

### 14) Dynamic Combo Pricing

```bash
chat2stock combo-pricing --structured data/outputs/structured_orders.csv --sentiment-report data/outputs/sentiment_report.csv --context data/sample_context.csv --output data/outputs/combo_offer.json
```

### 15) Live Testbed Simulation

```bash
chat2stock live-testbed --messages data/sample_messages.jsonl --inventory data/sample_inventory.csv --context data/sample_context.csv --step-size 2 --horizon 7 --output data/outputs/live_testbed.json
```

## Data Contract

Input JSONL expected fields per record:

- `message_id`: unique id
- `source`: e.g., `whatsapp`, `ledger`, `feedback`
- `text`: raw unstructured text
- `timestamp`: ISO timestamp (optional but recommended)
- `author`: optional

Input CSV expected columns:

- required: `message_id`, `text`
- optional: `source`, `timestamp`, `author`

Ground truth CSV for benchmarking expected columns:

- `message_id`
- `item`
- `quantity`

Context CSV expected columns:

- required: `date`
- optional: `exam_flag`, `holiday_flag`, `festival_flag`, `temp_c`, `rain_mm`

Inventory CSV expected columns:

- required: `item`, `current_stock`, `reorder_point`, `supplier_name`, `supplier_phone`
- optional: `pack_size`, `lead_days`, `style`

Output structured table fields:

- `message_id`
- `source`
- `timestamp`
- `item`
- `quantity`
- `event_time`
- `confidence`
- `normalized_text`

## How To Publish This Work

1. Extend domain lexicon to local menu and language variants.
2. Add annotation guidelines and human-labeled benchmark set.
3. Compare extraction precision/recall against spaCy or transformer baselines.
4. Report forecast error metrics (MAPE, RMSE) by item category.
5. Submit to applied AI, retail analytics, or data engineering conferences/journals.

For package and repository release automation, see `docs/publishing.md`.
For complete deployment instructions, see `docs/deployment.md`.

## Precision Note

No forecasting or NLP system can guarantee perfect precision on every unseen dataset. To maximize reliability:

1. Keep timestamps consistent and in ISO format where possible.
2. Expand item aliases in `src/chat2stock/nlp.py` for your local menu names.
3. Run `chat2stock benchmark` regularly with labeled ground truth.
4. Retrain or upgrade forecasting model after collecting more history.

## Multimodal Research Extensions

1. OCR + NLP for low-fidelity handwritten records is implemented via `chat2stock ocr-extract` and `/api/ocr-analyze`.
2. Hyper-local contextual modeling is available via `chat2stock context-forecast` and `/api/context-forecast`.
3. On-device private inference is available via `chat2stock private-insight` and `/api/private-insight`.
4. Code-mixed sentiment and priority flags are available via `chat2stock sentiment` and `/api/sentiment`.

## New Agentic Extensions

1. Deep linguistic analysis is available via `chat2stock linguistics` and `/api/linguistics`.
2. Autonomous procurement planning is available via `chat2stock agentic-procure` and `/api/agentic-procurement`.
3. Hyper-local combo pricing generation is available via `chat2stock combo-pricing` and `/api/combo-pricing`.

## XAI Trust Layer

Each prediction and autonomous action includes a one-sentence `xai_explanation` field to make model behavior understandable for non-technical business owners.

- Forecast outputs include a reason for trend direction and driver summary.
- Procurement actions include shortage rationale and confidence-grounded reorder explanation.
- Combo pricing outputs include weather/surplus/sentiment reasoning.

This supports trust-building and adoption studies for small retailers.

## Live Testbed Implementation

The live testbed replays messages in incremental cycles and generates:

1. demand snapshots
2. procurement actions
3. combo offers
4. cycle-level XAI summaries

Use it to validate behavior before real-world rollout.

## Windows Run Instructions

### One Command For Full Deployment

Use this single command from project root:

```powershell
.\deploy_all.cmd
```

Useful flags:

```powershell
.\deploy_all.cmd --install-ocr --install-edge
.\deploy_all.cmd --skip-tests
.\deploy_all.cmd --start-api
```

1. Create and activate environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Install package:

```powershell
python -m pip install -e .[dev]
```

3. Run extraction on custom CSV dataset:

```powershell
python -m chat2stock.cli extract --input data/custom_messages.csv --output data/outputs/custom_structured.csv
```

4. Run forecast with automatic model selection and prediction intervals:

```powershell
python -m chat2stock.cli forecast --structured data/outputs/custom_structured.csv --item cappuccino --horizon 7 --model auto --interval-level 0.9 --output data/outputs/custom_forecast.csv
```

5. Run benchmark:

```powershell
python -m chat2stock.cli benchmark --input data/sample_messages.jsonl --ground-truth data/sample_ground_truth.csv --item cappuccino --horizon 2 --model auto --interval-level 0.9 --output data/outputs/benchmark.json
```

6. OCR extraction from image (requires OCR extras and Tesseract):

```powershell
python -m chat2stock.cli ocr-extract --image <path_to_bill_image> --languages eng --output data/outputs/ocr_structured.csv
```

7. Context-aware forecast:

```powershell
python -m chat2stock.cli context-forecast --structured data/outputs/custom_structured.csv --context data/sample_context.csv --item tea --horizon 7 --interval-level 0.9 --output data/outputs/context_forecast.csv
```

8. Code-mixed sentiment report:

```powershell
python -m chat2stock.cli sentiment --input data/sample_feedback.csv --output data/outputs/sentiment_report.csv
```

9. Local private insight:

```powershell
python -m chat2stock.cli private-insight --structured data/outputs/custom_structured.csv --context-note "Exam week and cooler weather"
```

10. Deep linguistic analysis:

```powershell
python -m chat2stock.cli linguistics --input data/sample_messages.jsonl --output data/outputs/linguistics_report.csv
```

11. Agentic procurement plan:

```powershell
python -m chat2stock.cli agentic-procure --structured data/outputs/structured_orders.csv --inventory data/sample_inventory.csv --horizon 7 --output data/outputs/procurement_plan.json
```

12. Dynamic combo pricing:

```powershell
python -m chat2stock.cli combo-pricing --structured data/outputs/structured_orders.csv --sentiment-report data/outputs/sentiment_report.csv --context data/sample_context.csv --output data/outputs/combo_offer.json
```

13. Live testbed simulation:

```powershell
python -m chat2stock.cli live-testbed --messages data/sample_messages.jsonl --inventory data/sample_inventory.csv --context data/sample_context.csv --step-size 2 --horizon 7 --output data/outputs/live_testbed.json
```

14. Start web interface:

```powershell
python -m uvicorn chat2stock.api:app --host 127.0.0.1 --port 8000
```

15. Optional API health check without PowerShell warning prompt:

```powershell
Invoke-WebRequest -UseBasicParsing -Uri http://127.0.0.1:8000/api/health
```

## License

MIT
