"""Проверка без съёмки. Все файлы создаются во временной папке."""
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from projection import Camera, Diamond, process, read_config, ROOT

cfg = read_config(ROOT / "leftImage.yml")
diamond = Diamond(cfg)
a, b = diamond.rotated(0), diamond.rotated(0.5)
assert not np.allclose(a, b)
assert np.allclose(b.mean(axis=0), diamond.center)
assert np.allclose(a[4:], b[4:])
assert np.allclose(np.linalg.norm(a - diamond.center, axis=1),
                   np.linalg.norm(b - diamond.center, axis=1))
size = (360, 640)
camera = Camera(cfg, size)
assert np.allclose(camera.R @ [0, 0, cfg["camera_height"]] + camera.t, 0)
with TemporaryDirectory() as folder:
    root = Path(folder)
    video = root / "test.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 24, size)
    assert out.isOpened()
    for _ in range(24):
        out.write(np.full((640, 360, 3), 50, np.uint8))
    out.release()
    process(video, cfg, root)
    for name in ("scene.avi", "result.avi"):
        cap = cv2.VideoCapture(str(root / name))
        assert cap.get(cv2.CAP_PROP_FPS) == 24
        frames = [cap.read()[1] for _ in range(24)]
        assert all(f is not None and f.shape == (640, 360, 3) for f in frames)
        assert not cap.read()[0]
        cap.release()
    first, later = frames[0], frames[12]
    assert cv2.absdiff(first, later).max() > 100
    # MJPEG слегка меняет яркость, сравниваем положение обеих линий.
    for region in (slice(0, 180), slice(180, 360)):
        x1 = np.where(first[460:, region, 2] > 180)[1]
        x2 = np.where(later[460:, region, 2] > 180)[1]
        assert len(x1) and len(x2) and abs(x1.mean() - x2.mean()) < 1
    assert first[460:].max() > 180
print("Проверки пройдены.")
