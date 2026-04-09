# Deployment Guide

This guide covers complete deployment for Chat2Stock from local validation to production hosting.

## 1. Deployment Prerequisites

1. Install Python 3.10+.
2. Install Git.
3. Ensure PowerShell execution policy allows virtual environment activation:
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
4. Optional for OCR workloads:
   Install Tesseract OCR and add it to PATH.
5. Optional for on-device GGUF insights:
   Prepare a local GGUF model file and enough RAM for inference.

## 2. Get the Project

1. Clone repository.
2. Open project root in terminal.
3. Confirm key files exist:
   pyproject.toml
   src/chat2stock/api.py
   README.md

## 3. Create Runtime Environment

1. Create virtual environment:
   python -m venv .venv
2. Activate on Windows:
   .venv\Scripts\Activate.ps1
3. Install core dependencies:
   python -m pip install --upgrade pip
   python -m pip install -e .[dev]
4. Optional OCR extras:
   python -m pip install -e .[dev,ocr]
5. Optional edge GGUF extras:
   python -m pip install -e .[dev,edge]

## 4. Pre-Deployment Validation

1. Lint:
   python -m ruff check .
2. Test suite:
   $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
   python -m pytest -q
3. Smoke extraction:
   python -m chat2stock.cli extract --input data/sample_messages.jsonl --output data/outputs/structured_orders.csv
4. Smoke API startup:
   python -m uvicorn chat2stock.api:app --host 127.0.0.1 --port 8000
5. Health check:
   Invoke-WebRequest -UseBasicParsing -Uri http://127.0.0.1:8000/api/health

## 5. Data and Folder Preparation

1. Ensure write folders exist:
   data/outputs
2. Prepare operational files:
   message stream file (.jsonl or .csv)
   context file (date + optional weather/exam/festival flags)
   inventory file (item, current_stock, reorder_point, supplier fields)
3. For production OCR, verify image upload size limits in reverse proxy if enabled.

## 6. Deployment Mode A: Single-Machine API (Windows)

Use this for pilot rollout at one cafe/store.

1. Start server manually:
   python -m uvicorn chat2stock.api:app --host 0.0.0.0 --port 8000
2. Restrict firewall to trusted local network if needed.
3. Confirm browser access from local clients.

## 7. Deployment Mode B: Windows Service with NSSM

Use this for always-on operation after reboot.

1. Install NSSM.
2. Create service:
   nssm install Chat2StockAPI
3. Set application path:
   c:\Users\HP\Desktop\new\.venv\Scripts\python.exe
4. Set arguments:
   -m uvicorn chat2stock.api:app --host 0.0.0.0 --port 8000
5. Set startup directory:
   c:\Users\HP\Desktop\new
6. Configure stdout/stderr log files.
7. Start service:
   nssm start Chat2StockAPI
8. Verify service and health endpoint.

## 8. Deployment Mode C: Docker

1. Build image:
   docker build -t chat2stock:latest .
2. Run container:
   docker run -d --name chat2stock -p 8000:8000 chat2stock:latest
3. Mount data volume for persistent outputs if needed.
4. Health check:
   curl http://127.0.0.1:8000/api/health

## 9. Reverse Proxy and TLS (Public Deployment)

If exposing publicly, place a reverse proxy in front.

1. Put Nginx or Caddy in front of API.
2. Terminate TLS at proxy.
3. Forward to local API host and port.
4. Set upload size limits for OCR and CSV files.
5. Enable request timeout limits.

## 10. Security and Privacy Checklist

1. Keep data local for privacy-sensitive deployments.
2. Restrict API ingress by IP where possible.
3. Rotate system credentials regularly.
4. Avoid storing supplier phone numbers in plain logs.
5. Backup input/output files with access controls.
6. If using GGUF models, keep model files on encrypted disk.

## 11. Production Workflows to Verify

1. Forecast with XAI:
   python -m chat2stock.cli forecast --structured data/outputs/structured_orders.csv --item tea --horizon 5 --model auto --interval-level 0.9 --output data/outputs/xai_forecast.csv
2. Agentic procurement with one-sentence explanation:
   python -m chat2stock.cli agentic-procure --structured data/outputs/structured_orders.csv --inventory data/sample_inventory.csv --horizon 5 --output data/outputs/xai_procurement.json
3. Dynamic combo pricing with XAI:
   python -m chat2stock.cli combo-pricing --structured data/outputs/structured_orders.csv --sentiment-report data/outputs/sentiment_report.csv --context data/sample_context.csv --output data/outputs/xai_combo.json
4. Live testbed simulation:
   python -m chat2stock.cli live-testbed --messages data/sample_messages.jsonl --inventory data/sample_inventory.csv --context data/sample_context.csv --step-size 2 --horizon 5 --output data/outputs/live_testbed.json

## 12. CI/CD and Release

1. CI checks run from workflow:
   .github/workflows/ci.yml
2. Package release workflow:
   .github/workflows/publish.yml
3. For PyPI release:
   update version in pyproject.toml
   create GitHub release tag
   publish workflow triggers automatically

## 13. Operational Monitoring

1. Track daily run success/failure logs.
2. Record counts for:
   extracted rows
   procurement actions
   live testbed cycles
3. Alert when health endpoint fails repeatedly.
4. Keep a weekly snapshot of output files for drift analysis.

## 14. Rollback Plan

1. Keep previous working package build or commit hash.
2. If new release fails:
   stop service
   reinstall previous version
   restart service
3. Re-run health check and smoke commands.

## 15. Go-Live Checklist

1. Lint and tests passed.
2. API health stable for 24 hours.
3. XAI explanations visible in outputs.
4. Procurement actions require manual one-tap approval before sending.
5. Backup strategy verified.
6. Team knows restart and rollback steps.
