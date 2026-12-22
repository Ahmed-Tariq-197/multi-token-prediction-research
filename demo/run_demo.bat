@echo off
chcp 65001 >nul
setlocal
REM Phase 2 live demo: Base NTP vs Standard MTP vs Improved MTP (Soft-MTP) + bonus (CUDA Graph decoding)
REM Double-click, or run from a terminal:  demo\run_demo.bat "Your own prompt here"
cd /d "%~dp0.."
set "PY=%CD%\.venv\Scripts\python.exe"
set "M=demo_models\runs"
if not exist "%PY%" goto setup
if not exist "%M%\soft_mtp_k4_s1\final.pt" goto setup
goto run
:setup
set "NOPAUSE=1"
call "%~dp0setup.bat"
set "NOPAUSE="
if not exist "%M%\soft_mtp_k4_s1\final.pt" goto end
:run
set "PROMPT=%~1"
if "%PROMPT%"=="" set "PROMPT=The water cycle describes how water moves"
set "PYTHONPATH=src"
"%PY%" scripts\demo.py --base "%M%\base_ntp_s1" --mtp "%M%\mtp_k4_s1" --improved "%M%\soft_mtp_k4_s1" --tokenizer demo_models\tokenizer.json --prompt "%PROMPT%" --new-tokens 60 --bonus
:end
if not defined NOPAUSE pause
endlocal
