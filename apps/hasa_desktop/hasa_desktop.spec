# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Standalone H-ASA Desktop GUI (Windows onedir .zip & macOS .app/.dmg)."""
from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

try:
    from PyInstaller.utils.hooks import collect_dynamic_libs
except ImportError:
    collect_dynamic_libs = None

REPO_ROOT = Path(SPECPATH).resolve().parents[1]
APP_ENTRY = str(REPO_ROOT / "apps" / "hasa_desktop" / "launcher.py")
UI_HTML = str(REPO_ROOT / "apps" / "hasa_desktop" / "ui.html")

# Collect full pywebview platform modules + native runtime data/DLLs (WebView2 on Win, Cocoa on macOS)
webview_hidden = []
webview_datas = []
webview_binaries = []
try:
    webview_hidden = collect_submodules("webview")
    webview_datas = collect_data_files("webview")
    if collect_dynamic_libs is not None:
        webview_binaries = collect_dynamic_libs("webview")
except Exception:
    webview_hidden = ["webview"]

if sys.platform == "win32":
    for extra_pkg in ("clr_loader", "pythonnet", "bottle", "proxy_tools"):
        try:
            webview_hidden += collect_submodules(extra_pkg)
            webview_datas += collect_data_files(extra_pkg)
            if collect_dynamic_libs is not None:
                webview_binaries += collect_dynamic_libs(extra_pkg)
        except Exception:
            pass
elif sys.platform == "darwin":
    for extra_pkg in ("objc", "AppKit", "WebKit", "Foundation"):
        try:
            webview_hidden += collect_submodules(extra_pkg)
        except Exception:
            pass

hiddenimports = sorted(
    set(
        collect_submodules("san")
        + collect_submodules("apps.hasa_desktop")
        + webview_hidden
        + ["webview"]
    )
)

block_cipher = None

a = Analysis(
    [APP_ENTRY],
    pathex=[str(REPO_ROOT)],
    binaries=webview_binaries,
    datas=[(UI_HTML, "apps/hasa_desktop")] + webview_datas,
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
    # Clean onedir layout on Windows/Linux (faster cold-start & fewer unsigned onefile Defender false positives)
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
