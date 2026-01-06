@echo off
echo ========================================
echo Livestock Breed Classifier Setup
echo ========================================
echo.

echo Setting up Python virtual environment...
python -m venv venv
if errorlevel 1 (
    echo Error: Failed to create virtual environment. Please ensure Python is installed.
    pause
    exit /b 1
)

echo Activating virtual environment...
call venv\Scripts\activate

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing dependencies...
echo This may take several minutes...

REM Install packages one by one to avoid conflicts
echo Installing NumPy...
pip install numpy==1.23.5

echo Installing TensorFlow CPU...
pip install tensorflow-cpu==2.11.0

echo Installing OpenCV...
pip install opencv-python==4.7.1.72

echo Installing Pillow...
pip install Pillow==9.5.0

echo Installing Flask and web dependencies...
pip install Flask==2.2.5 Flask-CORS==3.0.10 Werkzeug==2.2.3

echo Installing additional dependencies...
pip install scikit-learn==1.2.2 matplotlib==3.6.3 seaborn==0.12.2
pip install imageio==2.28.1 albumentations==1.3.0
pip install pandas==1.5.3 h5py==3.8.0
pip install python-dotenv==1.0.0 requests==2.28.2 tqdm==4.65.0

echo Creating demo model...
python create_demo_model.py

echo.
echo ========================================
echo Setup completed successfully!
echo ========================================
echo.
echo To run the application:
echo 1. Open a new command prompt in this directory
echo 2. Run: venv\Scripts\activate
echo 3. Run: python backend\app.py
echo.
echo The website will be available at: http://localhost:5000
echo.
pause