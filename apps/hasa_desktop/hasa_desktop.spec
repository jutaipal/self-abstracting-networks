# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Standalone H-ASA Desktop GUI (Windows .exe & macOS .app)."""
from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_submodules

REPO_ROOT = Path(SPECPATH).resolve().parents[1]
APP_ENTRY = str(REPO_ROOT / "apps" / "hasa_desktop" / "launcher.py")
UI_HTML = str(REPO_ROOT / "apps" / "hasa_desktop" / "ui.html")

hiddenimports = (
    collect_submodules("san")
    + collect_submodules("apps.hasa_desktop")
    + ["webview"]
)

block_cipher = None

a = Analysis(
    [APP_ENTRY],
    pathex=[str(REPO_ROOT)],
    binaries=[],
    datas=[(UI_HTML, "apps/hasa_desktop")],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "scipy", "sklearn", "matplotlib", "pandas", "optuna", "ortools", "pytest"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

if sys.platform == "darwin":
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="HASA-Desktop",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        argv_emulation=False,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.zipfiles,
        a.datas,
        strip=False,
        upx=False,
        name="HASA-Desktop",
    )
    app = BUNDLE(
        coll,
        name="HASA-Desktop.app",
        icon=None,
        bundle_identifier="org.jutaipal.hasa.desktop",
        info_plist={
            "CFBundleName": "H-ASA Desktop",
            "CFBundleDisplayName": "H-ASA Desktop",
            "CFBundleShortVersionString": "1.0.0",
            "CFBundleVersion": "1.0.0-rc1",
            "NSHighResolutionCapable": True,
        },
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.zipfiles,
        a.datas,
        [],
        name="HASA-Desktop",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
    )
