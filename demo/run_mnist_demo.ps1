# run_mnist_demo.ps1 — launch the MNIST text-to-image Gradio demo
# Usage:  powershell -ExecutionPolicy Bypass -File .\run_mnist_demo.ps1
# Or right-click -> Run with PowerShell.

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot   # repo root (demo/ is one level down)
$Python = Join-Path $ProjectRoot ".venv310\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    Write-Host "Python 3.10 venv not found at .venv310. Run setup first (see demo/SETUP_WINDOWS.md)." -ForegroundColor Red
    exit 1
}

Write-Host "Starting MNIST demo on http://127.0.0.1:7860 ..." -ForegroundColor Green
& $Python (Join-Path $PSScriptRoot "mnist_demo_app.py")
