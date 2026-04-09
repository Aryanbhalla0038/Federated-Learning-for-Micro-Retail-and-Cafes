param(
    [switch]$InstallOcr,
    [switch]$InstallEdge,
    [switch]$SkipLint,
    [switch]$SkipTests,
    [switch]$StartApi,
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"

function Write-Step {
    param([string]$Message)
    Write-Host "[deploy] $Message" -ForegroundColor Cyan
}

$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root

$venvPython = Join-Path $root ".venv\Scripts\python.exe"

Write-Step "Project root: $root"

if (-not (Test-Path $venvPython)) {
    Write-Step "Creating virtual environment"
    python -m venv .venv
}

if (-not (Test-Path $venvPython)) {
    throw "Python virtual environment was not created successfully."
}

Write-Step "Upgrading pip"
& $venvPython -m pip install --upgrade pip

$extras = "dev"
if ($InstallOcr) { $extras = "$extras,ocr" }
if ($InstallEdge) { $extras = "$extras,edge" }

Write-Step "Installing package with extras: [$extras]"
& $venvPython -m pip install -e ".[${extras}]"

if (-not $SkipLint) {
    Write-Step "Running ruff lint"
    & $venvPython -m ruff check .
}

if (-not $SkipTests) {
    Write-Step "Running pytest"
    $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
    & $venvPython -m pytest -q
}

Write-Step "Ensuring output directory"
New-Item -ItemType Directory -Path "data/outputs" -Force | Out-Null

Write-Step "Running extraction"
& $venvPython -m chat2stock.cli extract --input data/sample_messages.jsonl --output data/outputs/structured_orders.csv

Write-Step "Running sentiment"
& $venvPython -m chat2stock.cli sentiment --input data/sample_feedback.csv --output data/outputs/sentiment_report.csv

Write-Step "Running forecast with XAI"
& $venvPython -m chat2stock.cli forecast --structured data/outputs/structured_orders.csv --item tea --horizon 5 --model auto --interval-level 0.9 --output data/outputs/xai_forecast.csv

Write-Step "Running agentic procurement"
& $venvPython -m chat2stock.cli agentic-procure --structured data/outputs/structured_orders.csv --inventory data/sample_inventory.csv --horizon 5 --output data/outputs/xai_procurement.json

Write-Step "Running combo pricing"
& $venvPython -m chat2stock.cli combo-pricing --structured data/outputs/structured_orders.csv --sentiment-report data/outputs/sentiment_report.csv --context data/sample_context.csv --output data/outputs/xai_combo.json

Write-Step "Running live testbed"
& $venvPython -m chat2stock.cli live-testbed --messages data/sample_messages.jsonl --inventory data/sample_inventory.csv --context data/sample_context.csv --step-size 2 --horizon 5 --output data/outputs/live_testbed.json

if ($StartApi) {
    Write-Step "Starting API server on ${BindHost}:$Port"
    & $venvPython -m uvicorn chat2stock.api:app --host $BindHost --port $Port
    exit $LASTEXITCODE
}

Write-Step "Deployment automation complete"
Write-Host "Run API manually with: .\\deploy_all.cmd --start-api" -ForegroundColor Green
