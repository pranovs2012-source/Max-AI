@echo off
title Mad Max — Windows Build
echo.
echo  ============================================================
echo   Mad Max — Building Windows .exe
echo  ============================================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Install from https://python.org
    pause & exit /b 1
)

:: Install build dependencies
echo [1/3] Installing build dependencies...
pip install pyinstaller waitress flask werkzeug >nul 2>&1
if errorlevel 1 (
    echo [ERROR] pip install failed.
    pause & exit /b 1
)
echo       Done.

:: Run PyInstaller
echo [2/3] Building MadMax.exe with PyInstaller...
cd Max.AI
pyinstaller launcher.spec --clean --noconfirm
if errorlevel 1 (
    echo [ERROR] PyInstaller build failed.
    pause & exit /b 1
)
echo       Done.

:: Move exe to dist folder at root
echo [3/3] Copying MadMax.exe to dist\...
cd ..
if not exist dist mkdir dist
copy /Y "Max.AI\dist\MadMax.exe" "dist\MadMax.exe" >nul
echo       Done.

echo.
echo  ============================================================
echo   Build complete!  dist\MadMax.exe is ready.
echo   Double-click it to launch Mad Max.
echo  ============================================================
echo.
pause
