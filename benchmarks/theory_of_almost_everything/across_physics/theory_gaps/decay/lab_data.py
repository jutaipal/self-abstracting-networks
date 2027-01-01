"""Goddard 2020, Mendeley Data v1, CC BY 4.0. https://doi.org/10.17632/tfcc3jk869.1"""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.request
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("LAB","lab"))
URL = "https://data.mendeley.com/public-api/zip/tfcc3jk869/download/1"
SOURCES = ("Sr90","Tl204","C14","Co60","Mn54","Ra226")
ENV = ("temperature","humidity","pressure")
PREFIX = ("GM_Sr","GM_Tl","Triatheler","NaI_Co","NaI_Mn","Perals","envirodata")


def fetch():
    ROOT.mkdir(parents=True,exist_ok=True)
    hashes = json.loads(Path("lab_hashes.json").read_text())
    archive = ROOT/"archive.zip"
    if not all((ROOT/k).exists() for k in hashes):
        if not archive.exists():
            with urllib.request.urlopen(URL,timeout=150) as src, archive.open("wb") as f:
                shutil.copyfileobj(src,f,1024**2)
        with zipfile.ZipFile(archive) as z:
            for name in hashes:
                dest = ROOT/name
                if not dest.exists():
                    with z.open("Multi year radiation measurement data/"+name) as src, dest.open("wb") as f:
                        shutil.copyfileobj(src,f,1024**2)
    for name,digest in hashes.items():
        with (ROOT/name).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
                raise ValueError("SHA-256 mismatch for "+name)
    return [ROOT/next(k for k in hashes if k.startswith(x)) for x in PREFIX]
