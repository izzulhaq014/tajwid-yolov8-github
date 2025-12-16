@echo off
REM Mendapatkan direktori dimana script ini berada
cd /d "%~dp0"

echo ========================================
echo   SISTEM DETEKSI TAJWID - YOLOv8
echo ========================================
echo.
echo Direktori: %CD%
echo.
echo Memeriksa dependencies...
python -m pip install -r requirements.txt --quiet
echo.
echo Menjalankan server...
echo.
python app.py
pause

