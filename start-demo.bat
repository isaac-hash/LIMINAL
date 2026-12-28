@echo off
REM LIMINAL live demo: starts the API (which also serves the web app) and opens /demo in your browser.
cd /d "%~dp0"
start "LIMINAL API" python -m uvicorn liminal_api.app:app --port 8088
echo Starting the API...
timeout /t 8 /nobreak >nul
start "" http://127.0.0.1:8088/demo
echo Demo page opened. Terminal version: python demo.py
