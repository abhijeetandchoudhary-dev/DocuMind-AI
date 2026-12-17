@echo off
setlocal
cd /d "%~dp0"
set URL=http://127.0.0.1:8003
echo Starting DocuMind AI Obsidian Instrument Studio at %URL% ...
start "" /b cmd /c "timeout /t 2 >nul & start "" %URL%"
".venv\Scripts\python.exe" -m uvicorn server:app --host 127.0.0.1 --port 8003

