@echo off
rem Builds dist\ULTIMA-slicer.exe on Windows (run from the repository root: packaging\build_exe.bat)
python -m pip install -r requirements.txt pillow pyinstaller || exit /b 1
python packaging\make_icon.py || exit /b 1
pyinstaller packaging\ultima.spec --noconfirm || exit /b 1
echo Done: dist\ULTIMA-slicer.exe
