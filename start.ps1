# Mendapatkan direktori dimana script ini berada
$scriptPath = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptPath

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  SISTEM DETEKSI TAJWID - YOLOv8" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Direktori: $PWD" -ForegroundColor Gray
Write-Host ""
Write-Host "Memeriksa dependencies..." -ForegroundColor Yellow
python -m pip install -r requirements.txt --quiet
Write-Host ""
Write-Host "Menjalankan server..." -ForegroundColor Green
Write-Host ""
python app.py
Write-Host ""
Write-Host "Tekan Enter untuk menutup..." -ForegroundColor Gray
Read-Host

