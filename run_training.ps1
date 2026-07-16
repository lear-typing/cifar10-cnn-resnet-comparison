$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$runner = Join-Path $PSScriptRoot "run_training.py"

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Windows virtual environment is missing. Run .\setup_windows.ps1 first."
}

& $python -u $runner @args
exit $LASTEXITCODE
