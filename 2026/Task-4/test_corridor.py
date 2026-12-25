"""Проверка двух режимов телефона на искусственных кадрах."""
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import run

with tempfile.TemporaryDirectory() as folder:
    cwd = Path.cwd()
    try:
        os.chdir(folder)
        Path("data/corridor").mkdir(parents=True)
        K = np.array([[500., 0, 180], [0, 500., 320], [0, 0, 1.]])
        fs = cv2.FileStorage("phone.yml", cv2.FILE_STORAGE_WRITE)
        fs.write("K", K)
        fs.write("D", np.zeros(5))
        fs.write("image_width", 360)
        fs.write("image_height", 640)
        fs.release()
        # Горизонт на y=270. Для высоты 1,5 м и дистанции 5 м проекция y=417,09.
        for scene in ("still", "move"):
            video = cv2.VideoWriter(f"data/corridor/{scene}.mp4",
                                    cv2.VideoWriter_fourcc(*"mp4v"), 30, (360, 640))
            for i in range(12):
                image = np.zeros((640, 360, 3), np.uint8)
                for x in (0, 70, 290, 359):
                    cv2.line(image, (180, 270 + (i if scene == "move" else 0)),
                             (x, 600), (255, 255, 255), 2)
                video.write(image)
            video.release()
            args = SimpleNamespace(scene=scene, frame=5, height=1.5, tape=5, point=(180,417))
            out = Path(scene)
            out.mkdir()
            cap = run.read_video(scene)
            try:
                run.analyze(args, cap, out)
            finally:
                cap.release()
            result = json.loads((out / "summary.json").read_text())
            assert result["detected"] >= 10 and (out / "ruler.jpg").is_file()
            if scene == "still":
                assert abs(result["distance_m"] - 5) < 0.3
    finally:
        os.chdir(cwd)
