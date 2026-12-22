@echo off
chcp 65001 >nul
setlocal
REM Discussion 2: run the project in front of the examiner, step by step.
cd /d "%~dp0.."
set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" (
  set "NOPAUSE=1"
  call "%~dp0setup.bat"
  set "NOPAUSE="
)
set "PYTHONPATH=src"

echo ================================================================
echo  STEP 1/3  Phase 2 tests: Soft-MTP gradient, lossless speculative decoding, CUDA Graph decoder
echo ================================================================
"%PY%" -m pytest -v tests/test_soft_mtp.py tests/test_speculative.py tests/test_fastdecode.py
echo.
echo Press any key for STEP 2 (live demo of the three models + bonus)...
pause >nul

echo ================================================================
echo  STEP 2/3  Live demo: Base NTP vs Standard MTP vs Improved MTP + bonus
echo ================================================================
call "%~dp0run_demo.bat" %1

echo ================================================================
echo  STEP 3/3  Final comparison table (real T4 results)
echo ================================================================
type results\phase2\summary.md
pause
endlocal
