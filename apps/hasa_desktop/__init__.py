"""Standalone cross-platform Desktop GUI for Self-Abstracting Networks (SAN & H-ASA).

Zero heavy runtime dependencies (pure Python stdlib + NumPy + `san`). Uses native OS
webview (`pywebview`: Edge WebView2 on Windows, WKWebView on macOS) when packaged as a
standalone executable, with seamless fallback to the system browser on `127.0.0.1`.
"""
from .backend import BUILTIN_PRESETS, HASADesktopBackend
from .server import HASADesktopServer

__all__ = ["BUILTIN_PRESETS", "HASADesktopBackend", "HASADesktopServer"]
