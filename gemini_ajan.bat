@echo off
title GIB Ozelge Hukuki Arastirma Ajani (Gemini)
cd /d "%~dp0"
echo Sanal ortam (venv) yukleniyor ve ajan baslatiliyor...
venv\Scripts\python.exe gemini_agent.py
if errorlevel 1 (
    echo.
    echo [HATA] Ajan beklenmedik bir sekilde sonlandi.
    pause
)
