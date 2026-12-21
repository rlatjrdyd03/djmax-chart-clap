@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

echo ============================================================
echo   채보 박자·클랩 분석기 - Chart ^& Gameplay Clap Analyzer
echo ============================================================
echo.

set "PY_EXE="
if exist ".venv\Scripts\python.exe" set "PY_EXE=.venv\Scripts\python.exe"
if defined PY_EXE goto :launch

where python >nul 2>&1
if errorlevel 1 goto :no_python

python -c "import fastapi, uvicorn, cv2, numpy, scipy, PIL, imageio_ffmpeg, yt_dlp" >nul 2>&1
if not errorlevel 1 (
    set "PY_EXE=python"
    goto :launch
)

echo [최초 실행] 전용 가상환경 .venv 를 생성하고 필요한 패키지를 설치합니다...
echo 약 1~2분 정도 걸릴 수 있으며, 다음 실행부터는 즉시 켜집니다.
echo.
python -m venv .venv
if errorlevel 1 goto :venv_fail
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>&1
".venv\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 goto :pip_fail
set "PY_EXE=.venv\Scripts\python.exe"
echo.
echo [완료] 필수 패키지 설치가 끝났습니다!
echo.

:launch
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"

echo [시작] 로컬 서버를 실행합니다: http://127.0.0.1:8765
echo 이 창을 닫으면 프로그램이 종료됩니다.
echo.
start "" /b powershell -NoProfile -Command "Start-Sleep -Milliseconds 1500; Start-Process 'http://127.0.0.1:8765'"
"%PY_EXE%" -m uvicorn server:app --host 127.0.0.1 --port 8765
echo.
echo [종료] 서버가 종료되었습니다.
pause
exit /b 0

:no_python
echo [오류] Python이 설치되어 있지 않습니다.
echo https://www.python.org/downloads/ 에서 Python 3.10 이상을 설치한 뒤
echo 설치 화면 하단의 "Add python.exe to PATH" 를 체크하고 다시 실행해 주세요.
echo.
pause
exit /b 1

:venv_fail
echo [오류] 가상환경 생성에 실패했습니다. Python 3.10 이상인지 확인해 주세요.
echo.
pause
exit /b 1

:pip_fail
echo [오류] 패키지 설치에 실패했습니다. 인터넷 연결을 확인한 뒤 다시 실행해 주세요.
echo.
pause
exit /b 1
