# ============================================
#  Univariate Forecast Agent — Dependency Setup
# ============================================
# Run this once on any new machine:
#   powershell -ExecutionPolicy Bypass -File install.ps1

Write-Host "============================================"
Write-Host " Univariate Forecast Agent - Setup"
Write-Host "============================================"

# Verify Python
$python = python --version 2>&1
Write-Host "Python: $python"

# Install all requirements
Write-Host "`nInstalling packages from requirements.txt..."
python -m pip install -r requirements.txt

if ($LASTEXITCODE -ne 0) {
    Write-Host "`nRetrying with --user flag..."
    python -m pip install --user -r requirements.txt
}

# Verify key packages
Write-Host "`nVerifying installations..."
python -c "
import pandas, numpy, statsmodels, lightgbm, fastapi, uvicorn
import prophet, pmdarima, sklearn, rapidfuzz
print('pandas:      ', pandas.__version__)
print('numpy:       ', numpy.__version__)
print('statsmodels: ', statsmodels.__version__)
print('lightgbm:    ', lightgbm.__version__)
print('fastapi:     ', fastapi.__version__)
print('prophet:     ', prophet.__version__)
print('pmdarima:    ', pmdarima.__version__)
print('scikit-learn:', sklearn.__version__)
print()
print('All packages verified OK!')
"

Write-Host "`nTo start the server:"
Write-Host "  python -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload"
