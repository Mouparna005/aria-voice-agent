@echo off
title Voice AI Backend (Port 8765)
cd /d "%~dp0Backend"
echo Starting Voice AI WebSocket Backend on ws://127.0.0.1:8765 ...
call venv\Scripts\activate.bat
python ws_server.py
pause

