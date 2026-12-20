@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONDONTWRITEBYTECODE=1
set PYTHONUTF8=1

if not exist "baslat.py" (
  echo [Yerli Yerinde] baslat.py bulunamadi. Lutfen once ZIP arsivini bir klasore cikarin.
  pause
  exit /b 1
)

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" baslat.py %*
  goto :end
)

py -3 --version >nul 2>&1
if not errorlevel 1 (
  py -3 baslat.py %*
  goto :end
)

python --version >nul 2>&1
if not errorlevel 1 (
  python baslat.py %*
  goto :end
)

echo [Yerli Yerinde] Python 3 bulunamadi. Python 3.10+ kurup tekrar deneyin.
echo Kurulum: python -m pip install -r requirements.txt
pause
exit /b 1

:end
if errorlevel 1 pause
