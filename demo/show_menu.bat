@echo off
setlocal
chcp 65001 >nul
REM Discussion 2 "show me" menu: one number per grading-rubric criterion.
set "P=%~dp0"
set "REPO=%P%.."
cd /d "%REPO%"
set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" (
  set "NOPAUSE=1"
  call "%P%setup.bat"
  set "NOPAUSE="
)
set "PYTHONPATH=src"
set "ONE=%~1"

:menu
if defined ONE set "C=%ONE%"
if defined ONE goto dispatch
cls
echo ================================================================
echo   Phase 2 - show me menu (grading rubric)
echo ================================================================
echo   1  Improvement correctly implemented (6)  - Soft-MTP code + config + tests
echo   2  Fair three-model comparison (5)        - same init/data/budget + final table
echo   3  Target metric: speculative decoding    - lossless accept rule + tests
echo   4  Ablations and analysis (3)             - ablation tables + figure
echo   5  Paper and repository (2)               - paper PDF + README + all 109 tests
echo   6  LIVE DEMO (4)                          - three models + bonus
echo   7  BONUS (+5)                             - CUDA Graph code + test + numbers
echo   0  Exit
echo.
set "C="
set /p C=Choose a number: 
:dispatch
if "%C%"=="1" goto one
if "%C%"=="2" goto two
if "%C%"=="3" goto three
if "%C%"=="4" goto four
if "%C%"=="5" goto five
if "%C%"=="6" goto six
if "%C%"=="7" goto seven
if "%C%"=="0" goto :eof
if defined ONE goto :eof
goto menu

:one
where code >nul 2>&1 && call code -g "src\mtp\loss.py:54"
echo --- The ONLY difference between Standard MTP and Improved MTP configs:
git --no-pager diff --no-index configs/mtp_k4.yaml configs/soft_mtp_k4.yaml
echo.
echo --- Soft-MTP tests (float64: same loss, closed-form gradient, W unchanged, trunk changes):
"%PY%" -m pytest -v tests/test_soft_mtp.py
goto done

:two
where code >nul 2>&1 && call code -g "src\mtp\model.py:132"
where code >nul 2>&1 && call code -g "src\mtp\data.py:28"
echo --- model.py:132 per-parameter seeded init (k=4 trunk identical to Base); data.py:28 stateless sampler (identical batches)
echo.
type results\phase2\summary.md
goto done

:three
where code >nul 2>&1 && call code -g "src\mtp\speculative.py:106"
echo --- Lossless self-speculative decoding tests (greedy identical; sampling = exact distribution):
"%PY%" -m pytest -v tests/test_speculative.py
goto done

:four
start "" "results\phase2\figures\ablation_tau.png"
"%PY%" -c "t=open('results/phase2/summary.md',encoding='utf-8').read(); print(t[t.index('## Ablations'):t.index('## Bonus')])"
goto done

:five
start "" "paper\main.pdf"
where code >nul 2>&1 && call code -g "README.md"
echo --- Full test suite (Phase 1 + Phase 2), about 2 minutes:
"%PY%" -m pytest -q
goto done

:six
call "%P%run_demo.bat"
goto done

:seven
where code >nul 2>&1 && call code -g "src\mtp\fastdecode.py:87"
start "" "results\phase2\figures\bonus.png"
echo --- Static decoder gives exactly the same tokens as standard decoding:
"%PY%" -m pytest -v tests/test_fastdecode.py
"%PY%" -c "t=open('results/phase2/summary.md',encoding='utf-8').read(); print(t[t.index('## Bonus'):])"
goto done

:done
if defined ONE goto :eof
pause
goto menu
