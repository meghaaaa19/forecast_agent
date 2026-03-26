@echo off
echo ============================================
echo  Univariate Forecast Agent - Dependency Setup
echo ============================================

python --version 2>nul
if errorlevel 1 (
    echo ERROR: Python not found. Install Python 3.9+ or Anaconda first.
    pause
    exit /b 1
)

echo.
echo Installing all packages...
pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo Some packages failed. Retrying with --user flag...
    pip install --user -r requirements.txt
)

echo.
echo Verifying key packages...
python -c "import pandas, numpy, statsmodels, lightgbm, fastapi, prophet, pmdarima, sklearn; print('All OK')"

if errorlevel 1 (
    echo WARNING: Some packages may not have installed correctly.
) else (
    echo.
    echo All packages installed successfully!
    echo.
    echo To start the server, run:
    echo   python -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload
)

pause
