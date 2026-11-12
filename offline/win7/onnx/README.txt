Windows 7 / CPython 3.8 x64 / ONNX offline build packages

Run WIN7_prepare.bat, then WIN7_build_only.bat from the repository root.
No PyPI connection or pip upgrade is performed. Git must download these files first.
Existing build BAT files are unchanged and still use their original online workflow.
Python 3.8 x64 and Windows system prerequisites must already be installed.
Torch packages are NOT included.

Sources: https://pypi.org/simple/ (official PyPI).
50 wheels were downloaded directly. proxy_tools 0.1.0 is a pure-Python
wheel built with pip wheel from its official PyPI source distribution.
Licenses are retained inside the wheels. See each dist-info directory.
manifest.json records SHA256 hashes. requirements.lock pins every package.

Validation: all dependency markers evaluated for Windows Python 3.8.10;
142 PE binaries scanned with the repository Windows 7 compatibility checker.
No flagged Windows 8+ static API imports. This is NOT a real Windows 7 run.
Actual Windows installation/build and pip 21.1.1 execution remain unverified.

2026-11-02 update: added scikit-learn 1.3.2, scipy 1.10.1, joblib 1.4.2, threadpoolctl 3.5.0.
55 wheels total. Additional 190 PE binaries scanned with no flagged Windows 8+ static imports.
Run WIN7_prepare.bat once after updating, then WIN7_build_only.bat. No internet needed.
Actual Windows 7 execution remains unverified. sklearn model training version must match 1.3.2.

2026-11-09 VC runtime fix:
The Win7 spec pins app-local msvcp140.dll from the hash-checked sklearn wheel,
vcruntime140_1.dll from the pandas wheel, and vcruntime140.dll from Python 3.8.
It replaces matching DLLs discovered by PyInstaller, including package subfolders.
Run WIN7_build_only.bat again and deploy the entire new ChamberInspect_WIN7 folder.
Do not copy only the EXE into an old deployment folder. See docs/Win7_CreateFile2_복구.md.
Static checks are not a substitute for an actual Win7 execution test.
