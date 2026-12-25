"""Подготовить скрипты Садекова и матрицу камеры телефона."""
import json
import shutil
import sys
from pathlib import Path
from urllib.request import urlopen
import cv2
import numpy as np

root = Path(__file__).resolve().parent
book = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
url = "https://raw.githubusercontent.com/sadekovlar/cv_book/d3be60d6e310142f868dce092a99ee3b14fcc5ff/"
for file in ("Module_5/ground_ruler.py", "Module_5/vanishing_point.py",
             *("srccam/srccam/" + name + ".py" for name in ("camera", "calib", "point", "load_calib"))):
    target = root / "vendor" / file
    target.parent.mkdir(parents=True, exist_ok=True)
    if book:
        shutil.copyfile(book / file, target)
    elif not target.exists():
        target.write_bytes(urlopen(url + file, timeout=40).read())

data = json.loads((root.parent / "Task-1/results/calibration.json").read_text())
fs = cv2.FileStorage("phone.yml", cv2.FILE_STORAGE_WRITE | cv2.FILE_STORAGE_MEMORY)
for key in ("K", "D"):
    fs.write(key, np.array(data[key]))
fs.write("image_width", data["image_size"][0])
fs.write("image_height", data["image_size"][1])
(root / "phone.yml").write_text(fs.releaseAndGetString(), encoding="ascii")
