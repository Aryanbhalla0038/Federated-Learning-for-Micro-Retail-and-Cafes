Write-Host "=== CHAI CHURI AI MONITOR ===" -ForegroundColor Cyan

# Step 13.3: Alert when health endpoint fails
$health = Invoke-WebRequest -Uri http://127.0.0.1/api/health -UseBasicParsing -ErrorAction SilentlyContinue
if ($health.StatusCode -eq 200) {
    Write-Host "[OK] API is Online and Healthy." -ForegroundColor Green
} else {
    Write-Host "[ALERT] API IS DOWN! Restart Docker containers." -ForegroundColor Red
}

# Step 13.2: Record counts for extracted rows
if (Test-Path "data\outputs\structured_orders.csv") {
    $rows = (Import-Csv "data\outputs\structured_orders.csv").Count
    Write-Host "[INFO] Total orders extracted so far: $rows" -ForegroundColor Yellow
}

# Step 13.1 & 13.4: Log check and Snapshot reminder
Write-Host "[INFO] NSSM logs are saving to the \logs\ folder."
Write-Host "[ACTION REQUIRED] Remember to run the Step 10 Zip command every Sunday for drift analysis!" -ForegroundColor Magenta
Write-Host "============================="