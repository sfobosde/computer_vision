"""Загрузка учебных скриптов и весов на новом компьютере."""
from pathlib import Path
from urllib.request import urlopen
import hashlib

BASE = Path(__file__).resolve().parent / "vendor/cv_book"
BOOK = "sadekovlar/cv_book/d3be60d6e310142f868dce092a99ee3b14fcc5ff"
MODEL = "magicleap/SuperPointPretrainedNetwork/1fda796addba9b6f8e79d586a3699700a86b1cea"


def fetch(repo, filename, folder):
    target = folder / filename
    if target.exists():
        data = target.read_bytes()
    else:
        with urlopen(f"https://raw.githubusercontent.com/{repo}/{filename}", timeout=90) as response:
            data = response.read()
    if filename.endswith(".pth") and hashlib.sha256(data).hexdigest() != (
        "52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e"
    ):
        raise ValueError("Контрольная сумма весов не совпала")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    print(filename)


if __name__ == "__main__":
    for name in ("Module_4a/panorama.py", "Module_4b/superpoint_video_match.py"):
        fetch(BOOK, name, BASE)
    for name in ("demo_superpoint.py", "superpoint_v1.pth", "LICENSE"):
        fetch(MODEL, name, BASE / "Module_4b/SuperPointPretrainedNetwork")
