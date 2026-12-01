# ULTIMA - 5-axis FDM slicer

Offline CAM pipeline for a 5-axis (XYZ + B + C) FDM printer running Klipper.
It slices a model, plans the toolpath, solves the machine axes and writes G-code.
A desktop app (PyQt6) shows every step.

## Run it

### Option 1: Windows exe (no Python needed)

Download `ULTIMA-slicer.exe` and double click it.
The exe is built by GitHub: open the repository, go to **Actions > Build Windows exe > Run workflow**,
then download `ULTIMA-slicer-windows` from the finished run.
To build it yourself on Windows: `packaging\build_exe.bat` (result: `dist\ULTIMA-slicer.exe`).

### Option 2: from source

Needs Python 3.10 or newer.

```
git clone https://github.com/B-Bxxxx/Project-Ultima.git
cd Project-Ultima
python -m venv .venv
.venv\Scripts\activate          (Linux / Mac: source .venv/bin/activate)
pip install -r requirements.txt
python run.py
```

## Use it

1. Choose a part (built-in shape or **Upload STL**) and place it (rotate, centre, drop to bed).
2. Choose a **function** (how the layers are shaped) and a **machine**.
3. Press **Run CAM Pipeline**. Look at the stages in the tabs 0 to 3.
4. Check the G-code in tab 4 and 5, then **Export G-code**.

Settings can be saved and loaded as a project file (JSON).

## How it works

```
model -> Stage 1 slicing -> Stage 2 toolpath -> Stage 3 kinematics -> Stage 4 G-code
```

| Stage | What it does | Code |
| --- | --- | --- |
| 1 | cuts the model into layers along a function (flat, tilted, wavy, centre line of a tube) | `src/stage1_slicer/` |
| 2 | makes walls, skin and infill, and the travel moves | `src/stage2_toolpath/` |
| 3 | turns tool positions and directions into machine axes (X Y Z B C) | `src/stage3_kinematics/` |
| 4 | writes Klipper G-code (extrusion, retract, feed rate) | `src/stage4_postproc/` |

## Folders

```
run.py             starts the app
src/
  gui_app.py       main window
  gui_check.py     G-code check tab
  common/          data classes, placement, G-code reader, helpers
  stage1_slicer/   layer strategies, function files, centre line
  stage2_toolpath/ walls, infill, travel
  stage3_kinematics/ machine solvers and machine files
  stage4_postproc/ G-code writer and its template
config/
  functions/       layer functions (JSON), listed in the app
  machines/        machine files (JSON), listed in the app
  print_profile.json  default print settings
tests/             automatic tests
docs/              notes on kinematics and known pitfalls
packaging/         Windows exe build (PyInstaller)
```

Own functions and machines are JSON files: copy one from `config/` and edit it.
Details: `ARCHITECTURE.md` (design), `docs/KINEMATICS.md`, `docs/PITFALLS.md`.

## Tests

```
pip install pytest
python -m pytest -q
```
