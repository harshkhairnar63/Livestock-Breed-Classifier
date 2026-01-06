@echo off
echo ========================================
echo Starting Livestock Breed Classifier
echo ========================================
echo.

if not exist "venv" (
    echo Error: Virtual environment not found!
    echo Please run setup_windows.bat first to install dependencies.
    pause
    exit /b 1
)

echo Activating virtual environment...
call venv\Scripts\activate

echo Starting Flask application...
echo.
echo The website will be available at: http://localhost:5000
echo Press Ctrl+C to stop the application
echo.

python backend\app.py
pause