@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ====================================================================
echo   GENC OZELGE - React + FastAPI (Birebir UI)
echo ====================================================================
echo   http://localhost:8000
echo ====================================================================
start "" "http://localhost:8000"
venv\Scripts\python.exe web\server.py
pause
