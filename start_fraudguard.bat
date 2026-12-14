
@echo off
title FraudGuard AI Launcher

cd /d "C:\Users\samap\OneDrive\Desktop\internship project"

echo =====================================
echo       Starting FraudGuard AI
echo =====================================
echo.

start "FraudGuard AI Server" cmd /k ""C:\Users\samap\AppData\Local\Python\pythoncore-3.14-64\python.exe" app.py"

timeout /t 5 /nobreak >nul

start "" http://127.0.0.1:5000

exit
