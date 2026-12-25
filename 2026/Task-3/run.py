"""Запуск обеих частей практической работы из любой папки."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
BOOK = Path("vendor/cv_book")


def run(script, *args):
    print("Запускаю", script, *args, flush=True)
    result = subprocess.run([sys.executable, "-X", "utf8", str(script), *args],
                            stdout=subprocess.PIPE, encoding="utf-8", check=True)
    print(result.stdout)
    return result.stdout


def inputs(folder, types, count):
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in types)
    if len(paths) != count:
        raise SystemExit(f"{folder}: требуется {count} файлов, найдено {len(paths)}")
    return paths


def panorama(work):
    photos = inputs("data/panorama", {".jpg", ".jpeg", ".png"}, 4)
    # Имена без кириллицы для cv2.imread под Windows, без изменения исходников.
    for i, photo in enumerate(photos):
        image = cv2.imdecode(np.fromfile(photo, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"Не читается {photo}")
        (work / f"{i}.png").write_bytes(cv2.imencode(".png", image)[1].tobytes())

    script = BOOK / "Module_4a/panorama.py"
    # На Windows glob возвращает каждый файл дважды для *.png и *.PNG.
    code = script.read_text(encoding="utf-8").replace(", 'JPG', 'JPEG', 'PNG'", "")
    local = work / "panorama.py"
    local.write_text(code, encoding="utf-8")
    out = Path("results/panorama")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "statistics.csv").open("w", newline="", encoding="utf-8-sig") as file:
        table = csv.writer(file, delimiter=";")
        table.writerow(["Детектор", "Точки 0", "Точки 1", "Точки 2", "Точки 3",
                        "Совпадения 0–1", "Инлайеры 0–1", "Совпадения 1–2",
                        "Инлайеры 1–2", "Совпадения 2–3", "Инлайеры 2–3"])
        for method in ("gftt", "harris", "orb"):
            log = run(local, "--input", str(work), "--out", str(out), "--detector", method)
            points = re.findall(r": (\d+) точек", log)
            pairs = re.findall(r"совпадений (\d+), инлайеров (\d+)", log)
            if len(points) != 4 or len(pairs) != 3:
                raise RuntimeError("Проверь вывод panorama.py")
            table.writerow([method, *points, *(n for pair in pairs for n in pair)])


def convert(path, target):
    cap = cv2.VideoCapture(str(path))
    writer = None
    try:
        ok, frame = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not ok or not fps > 0:
            raise SystemExit(f"Не читается {path}")
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
        if not writer.isOpened():
            raise SystemExit(f"Не удалось создать {target}")
        while ok:
            writer.write(frame)
            ok, frame = cap.read()
        return round(640 * h / w / 8), fps
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def videos(work, step):
    import filecmp
    a, b = inputs("data/videos", {".avi", ".mov", ".mp4"}, 2)
    if filecmp.cmp(a, b, shallow=False):
        raise SystemExit("Нужны два разных ракурса.")
    first, second = work / "1.avi", work / "2.avi"
    h1, fps1 = convert(a, first)
    h2, fps2 = convert(b, second)
    if h1 != h2 or abs(fps1 - fps2) > 0.5:
        raise SystemExit("Используй одинаковые пропорции кадра и частоту съёмки.")
    run(BOOK / "Module_4b/superpoint_video_match.py", "--video1", str(first),
        "--video2", str(second), "--step", str(step), "--out", "results/videos")


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["panorama", "videos", "all"])
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()
    if args.step < 1:
        parser.error("Шаг должен быть положительным")
    Path("work").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="work") as folder:
        work = Path(folder).relative_to(ROOT) if Path(folder).is_absolute() else Path(folder)
        if args.part != "videos":
            panorama(work)
        if args.part != "panorama":
            videos(work, args.step)
