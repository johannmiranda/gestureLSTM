# Programa para descargar los videos de ASL Citizen desde Kaggle.
# Los videos deben estar declarados en el archivo part.xlsx, en la columna "Video file" de cada hoja.
"""
Lo comandos a aprender son:
===========================
1) BYE
2) GOOD
3) HAPPY
4) HELLO
5) HELP
6) HOMEWORK
7) MORNING
8) VANILLA
"""

import sys, io, zipfile, urllib.request, urllib.parse, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

base = Path(sys.argv[1])
URL = "https://www.kaggle.com/api/v1/datasets/download/abd0kamel/asl-citizen/"
sheets = pd.read_excel(base / "part.xlsx", sheet_name=None)

def fetch(job):
    split, name = job
    dest = base / split / name
    if dest.exists() and dest.stat().st_size > 0:
        return split, name, "skip"
    url = URL + urllib.parse.quote(f"ASL_Citizen/videos/{name}", safe="")
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(url, timeout=120).read()
            if data[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    member = [m for m in z.namelist() if Path(m).name == name]
                    if not member:
                        return split, name, f"ERROR zip sin {name}: {z.namelist()}"
                    data = z.read(member[0])
            dest.write_bytes(data)
            return split, name, "ok"
        except Exception as e:
            err = e
            time.sleep(2 * (attempt + 1))
    return split, name, f"ERROR {err}"

jobs = [(s, str(f).strip()) for s, df in sheets.items() for f in df["Video file"].dropna()]
for s in sheets:
    (base / s).mkdir(exist_ok=True)
with ThreadPoolExecutor(8) as ex:
    errors = 0
    for split, name, st in ex.map(fetch, jobs):
        if st.startswith("ERROR"):
            errors += 1
            print(split, name, st, flush=True)
print(f"total={len(jobs)} errores={errors}")
