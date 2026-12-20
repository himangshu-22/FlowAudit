@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe goto install
py -3.12 -m venv .venv || python -m venv .venv || goto fail
:install
call .venv\Scripts\activate.bat || goto fail
python -m pip install -r requirements.txt || goto fail
python train.py || goto fail
python -m streamlit run app.py --server.address 127.0.0.1
exit /b
:fail
echo Setup stopped. Check the error above and README.md.
pause
