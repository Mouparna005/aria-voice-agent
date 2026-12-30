@echo off
title Corporate Web Portal (Port 3000)
cd /d "%~dp0frontend"
echo Starting Next.js Frontend on http://localhost:3000 ...
call npm run dev
pause

