@echo off
TITLE ROI Compression System Manager

:: Configuration
SET "PHP_PATH=C:\xampp\php\php.exe"
SET "BACKEND_DIR=%~dp0BACKEND"
SET "FRONTEND_DIR=%~dp0FRONTEND"

:MENU
cls
echo ====================================================
echo   ROI Compression System - Startup Manager
echo ====================================================
echo.
echo   1. Start Full System
echo   2. Exit
echo.
set /p choice="Select an option (1-2): "

if "%choice%"=="1" goto START_STANDARD
if "%choice%"=="2" goto exit
goto MENU

:START_STANDARD
echo.
echo [1/2] Launching Backend via Dev GUI (Auto-Run)...
start "ROI DEV GUI" cmd /k "cd /d %BACKEND_DIR% && .\venv\Scripts\activate && python dev_gui.py --run"
timeout /t 3 /nobreak > nul
echo [2/2] Launching PHP Frontend (via XAMPP)...
start "ROI FRONTEND (PHP)" cmd /k "cd /d %FRONTEND_DIR% && %PHP_PATH% -S localhost:8080"
goto SUCCESS

:SUCCESS
echo.
echo ====================================================
echo   SYSTEM READY
echo   - Backend:  http://localhost:8000
echo   - Frontend: http://localhost:8080
echo.
echo   To close: Close the individual terminal windows.
echo ====================================================
pause
exit
