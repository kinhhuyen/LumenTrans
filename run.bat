@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>&1
cd /d "%~dp0"

set "PYTHON_CMD="
where python >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=python"
) else (
    where py >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_CMD=py -3"
    )
)

if "%PYTHON_CMD%"=="" (
    echo [LumenTrans] Khong tim thay Python 3 trong PATH.
    echo Vui long cai dat Python 3.10+ tu https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)

%PYTHON_CMD% -c "import PyQt6, mss, numpy, PIL, requests, rapidocr, onnxruntime, cv2, keyboard" >nul 2>&1
if errorlevel 1 (
    echo [LumenTrans] Dang cai dat cac thu vien con thieu tu requirements.txt...
    %PYTHON_CMD% -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo [LumenTrans] Cai dat thu vien that bai. Vui long kiem tra ket noi mang hoac quyen truy cap.
        pause
        exit /b 1
    )
)

%PYTHON_CMD% main.py
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [LumenTrans] Ung dung ket thuc voi ma loi %EXIT_CODE%.
    pause
    exit /b %EXIT_CODE%
)

exit /b 0
