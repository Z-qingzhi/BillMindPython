@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist "app.py" goto missing_app

set "PYTHON=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON=%~dp0.venv\Scripts\python.exe"

"%PYTHON%" -c "import PIL, rapidocr_onnxruntime" >nul 2>&1
if errorlevel 1 goto install_deps
goto start_app

:install_deps
echo Installing dependencies...
"%PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto dependency_error

:start_app
echo Starting BillMind source mode...
"%PYTHON%" app.py
if errorlevel 1 goto runtime_error
endlocal
exit /b 0

:missing_app
echo app.py was not found. Put this BAT in the project root.
pause
exit /b 1

:dependency_error
echo Dependency installation failed.
pause
exit /b 1

:runtime_error
echo The application exited with an error.
pause
exit /b 1
