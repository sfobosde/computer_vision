"""Лабораторная № 2. Проекция дорожки и вращающегося ромба на видео."""
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


def read_config(path):
    fs = cv2.FileStorage(Path(path).read_text(encoding="utf-8-sig"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    if not fs.isOpened():
        raise ValueError(f"Не удалось открыть {path}")
    try:
        cfg = {}
        for key in fs.root().keys():
            node = fs.getNode(key)
            cfg[key] = node.mat() if key in ("K", "D") else node.real()
        return cfg
    finally:
        fs.release()


class Camera:
    def __init__(self, cfg, size):
        # При изменении разрешения без обрезки масштабируем координаты пикселей.
        sx, sy = size[0] / cfg["width"], size[1] / cfg["height"]
        if not np.isclose(sx, sy, rtol=0.005):
            raise ValueError("Пропорции кадра отличаются от калибровки. Проверь ориентацию и K.")
        self.K = np.diag([sx, sy, 1]) @ cfg["K"]
        self.D = cfg["D"]
        # В мире X вправо, Y вперёд, Z вверх. В камере Y вниз, Z вперёд.
        # При нулевом наклоне оптическая ось параллельна земле.
        self.r = np.array([np.pi / 2 + np.deg2rad(cfg["pitch_down"]), 0., 0.])
        self.R = cv2.Rodrigues(self.r)[0]
        center = np.array([0., 0., cfg["camera_height"]])
        self.t = -self.R @ center

    def project(self, points):
        points = np.asarray(points, dtype=np.float64)
        if np.any((points @ self.R.T + self.t)[:, 2] <= 0):
            raise ValueError("Часть объекта за камерой. Проверь расстояния в YAML.")
        uv, _ = cv2.projectPoints(points, self.r, self.t, self.K, self.D)
        return np.rint(uv.reshape(-1, 2)).astype(np.int32)


class WayEstimator:
    def __init__(self, camera, cfg):
        # Линии на Z=0 проецируем один раз. Промежуточные точки учитывают дисторсию.
        y = np.linspace(cfg["way_start"], cfg["way_length"], 120)
        self.lines = []
        for side in (-1, 1):
            x = np.full_like(y, side * cfg["way_width"] / 2)
            self.lines.append(camera.project(np.column_stack((x, y, np.zeros_like(y)))))

    def draw(self, frame):
        cv2.polylines(frame, self.lines, False, (40, 210, 255), 5, cv2.LINE_AA)


def multiply(q, p):
    """Произведение кватернионов в виде пар (скаляр, вектор)."""
    a, u = q
    b, v = p
    return a*b - u @ v, a*v + b*u + np.cross(u, v)


class Diamond:
    def __init__(self, cfg):
        self.center = np.array([cfg["shift_x"], cfg["shift_y"], cfg["shift_z"]])
        self.speed = np.deg2rad(cfg["degrees_per_second"])
        r, h = cfg["radius"], cfg["half_height"]
        self.vertices = np.array([[r,0,0], [0,r,0], [-r,0,0], [0,-r,0],
                                  [0,0,h], [0,0,-h]], dtype=float)

    def rotated(self, seconds):
        # Поворот q·p·q⁻¹ вокруг вертикальной оси, проходящей через центр фигуры.
        half = seconds * self.speed / 2
        q = np.cos(half), np.array([0., 0., np.sin(half)])
        inverse = q[0], -q[1]
        return self.center + np.array([
            multiply(multiply(q, (0., v)), inverse)[1] for v in self.vertices
        ])

    def draw(self, frame, camera, seconds):
        uv = camera.project(self.rotated(seconds))
        for i in range(4):
            for j in ((i + 1) % 4, 4, 5):
                cv2.line(frame, uv[i], uv[j], (255, 215, 30), 3, cv2.LINE_AA)
        for point in uv:
            cv2.circle(frame, point, 5, (255, 255, 255), -1, cv2.LINE_AA)


def process(source, cfg, output):
    if source.resolve() in [(output / name).resolve() for name in ("scene.avi", "result.avi")]:
        raise ValueError("Выбери другую папку вывода, чтобы сохранить исходник.")
    cap = cv2.VideoCapture(str(source))
    writers = []
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Не удалось прочитать видео {source}")
        size = frame.shape[1], frame.shape[0]
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Не удалось определить частоту кадров.")
        camera = Camera(cfg, size)
        way = WayEstimator(camera, cfg)
        diamond = Diamond(cfg)
        output.mkdir(parents=True, exist_ok=True)
        for name in ("scene.avi", "result.avi"):
            writer = cv2.VideoWriter(str(output / name), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
            if not writer.isOpened():
                raise ValueError(f"Ошибка записи {name}")
            writers.append(writer)
        index = 0
        while ok:
            writers[0].write(frame)
            way.draw(frame)
            diamond.draw(frame, camera, index / fps)
            writers[1].write(frame)
            if index == 0:
                (output / "preview.png").write_bytes(cv2.imencode(".png", frame)[1].tobytes())
            index += 1
            ok, frame = cap.read()
        print(f"Обработано кадров: {index}. Результаты: {output}")
    finally:
        cap.release()
        for writer in writers:
            writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "leftImage.yml")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    try:
        process(args.video, read_config(args.config), args.output)
    except (ValueError, KeyError, OSError, cv2.error) as error:
        parser.error(str(error))


