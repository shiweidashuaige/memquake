@echo off
rem ============================================================
rem  MemQuake one-click GitHub push
rem  1. Create an EMPTY repository on https://github.com/new
rem     (name it "memquake", do NOT add README/license there)
rem  2. Double-click this file and paste the repo URL, e.g.
rem     https://github.com/<your-name>/memquake.git
rem  3. A GitHub login window may pop up on first push - sign in once.
rem ============================================================
setlocal
set GIT="C:\Program Files\Git\cmd\git.exe"

set /p REPO_URL=Paste your new GitHub repo URL: 
if "%REPO_URL%"=="" (
    echo No URL given. Aborting.
    pause
    exit /b 1
)

cd /d "%~dp0"
%GIT% remote remove origin >nul 2>&1
%GIT% remote add origin %REPO_URL%
echo.
echo Pushing branch main to %REPO_URL% ...
%GIT% push -u origin main
if errorlevel 1 (
    echo.
    echo Push failed. Check the URL and your GitHub login, then rerun.
) else (
    echo.
    echo Done! Your project is live: %REPO_URL%
)
pause
