@echo off
chcp 65001 >nul
setlocal
REM One-time setup on a new Windows machine (needs Python 3.10+ and an internet connection):
REM   1) creates .venv in the repo  2) installs torch (CUDA build if an NVIDIA GPU is present, else CPU) + the project
REM   3) downloads the three trained models + tokenizer (~440 MB) from the GitHub release "phase2-demo-models".
cd /d "%~dp0.."
set "ROOT=%CD%"
set "PY=%ROOT%\.venv\Scripts\python.exe"
set "ASSET=releases/download/phase2-demo-models/phase2_demo_models.zip"
set "URL1=https://github.com/Ahmed-Tariq-197/multi-token-prediction-research/%ASSET%"
set "URL2=https://github.com/mufargella/multi-token-prediction-research/%ASSET%"

if exist "%PY%" goto deps
echo [1/3] Creating the virtual environment .venv ...
where py >nul 2>&1
if %errorlevel%==0 (py -3 -m venv .venv) else (python -m venv .venv)
if not exist "%PY%" (
  echo [error] Python 3.10+ was not found. Install it from https://www.python.org/downloads/ ^(tick "Add to PATH"^) and run this again.
  goto end
)

:deps
"%PY%" -c "import torch, tokenizers, yaml, pytest, mtp" >nul 2>&1
if %errorlevel%==0 goto models
echo [2/3] Installing torch and the project (first time only, a few minutes) ...
"%PY%" -m pip install --upgrade pip
"%PY%" -c "import torch" >nul 2>&1
if %errorlevel%==0 goto proj
where nvidia-smi >nul 2>&1
if %errorlevel%==0 "%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu126
"%PY%" -c "import torch" >nul 2>&1
if not %errorlevel%==0 "%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
:proj
"%PY%" -m pip install -e ".[dev]"
"%PY%" -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

:models
if exist "demo_models\runs\soft_mtp_k4_s1\final.pt" if exist "demo_models\runs\base_ntp_s1\final.pt" if exist "demo_models\runs\mtp_k4_s1\final.pt" if exist "demo_models\tokenizer.json" goto ok
echo [3/3] Downloading the trained models (~440 MB) ...
curl.exe -L --fail -C - -o demo_models.zip "%URL1%"
if not %errorlevel%==0 curl.exe -L --fail -C - -o demo_models.zip "%URL2%"
if not %errorlevel%==0 (
  echo [error] download failed. Download phase2_demo_models.zip by hand from the repo's Releases page into
  echo         %ROOT%  and run this again.
  goto end
)
tar -xf demo_models.zip
if not %errorlevel%==0 (
  echo [error] could not unzip demo_models.zip
  goto end
)
del demo_models.zip

:ok
echo.
echo Setup complete. Run demo\run_demo.bat (live demo), demo\show_project.bat or demo\show_menu.bat.
:end
if not defined NOPAUSE pause
endlocal
