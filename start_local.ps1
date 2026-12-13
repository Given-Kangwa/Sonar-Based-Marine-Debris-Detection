$ErrorActionPreference = "Stop"

$ProjectRoot = $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Checkpoint = Join-Path $ProjectRoot "runs\chain_aware_sampling\completion_to_50_epochs\weights\best.pt"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Project Python environment not found at '$Python'. Create or restore .venv first."
}

if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
    throw "Selected model checkpoint not found at '$Checkpoint'. Restore the final checkpoint before starting the API."
}

Push-Location $ProjectRoot
try {
    & $Python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
    if ($LASTEXITCODE -ne 0) {
        throw "Uvicorn exited with code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
