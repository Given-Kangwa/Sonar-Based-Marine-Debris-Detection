$ErrorActionPreference = "Stop"

$ProjectRoot = $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Frontend = Join-Path $ProjectRoot "local_frontend.py"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Project Python environment not found at '$Python'."
}

if (-not (Test-Path -LiteralPath $Frontend -PathType Leaf)) {
    throw "Local frontend file not found at '$Frontend'."
}

Push-Location $ProjectRoot
try {
    & $Python $Frontend
    if ($LASTEXITCODE -ne 0) {
        throw "Local frontend exited with code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
