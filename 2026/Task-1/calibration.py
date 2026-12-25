"""Калибровка по видео с плоской доской из 8 x 8 клеток."""
import argparse
import json
from pathlib import Path

import os
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")
import cv2
import numpy as np


# Считаем пересечения внутри доски, без внешнего контура.
PATTERN = (7, 7)


def board_points(square_mm):
    # Начало координат в первом внутреннем углу. Вся доска лежит на Z = 0.
    points = np.zeros((49, 3), dtype=np.float32)
    points[:, :2] = np.mgrid[0:7, 0:7].T.reshape(-1, 2) * square_mm
    return points


def collect_frames(video, step):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Не удалось открыть видео {video}. Проверь путь и кодек.")

    observations = []
    example = None
    size = None
    index = 0
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            number = index
            index += 1
            if number % step:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # NumPy хранит (высота, ширина), а OpenCV ожидает (ширина, высота).
            if size is None:
                size = gray.shape[::-1]
            elif size != gray.shape[::-1]:
                raise ValueError("Разрешение кадров меняется по ходу видео.")

            # Уменьшение сглаживает полосы печати. Возвращаем углы в исходный масштаб.
            small = cv2.resize(gray, None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA)
            found, corners = cv2.findChessboardCornersSB(
                small, PATTERN, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_NORMALIZE_IMAGE
            )
            if found:
                corners = (corners + 0.5) / 0.35 - 0.5
            print(f"Кадр {number}: {'найдены 49 углов' if found else 'доска не найдена'}")
            if found:
                # Уточняем положение каждого угла до долей пикселя.
                refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                observations.append(refined)
                if example is None:
                    example = frame
    finally:
        cap.release()

    if len(observations) < 3:
        raise ValueError(f"Подходящих кадров: {len(observations)}. Нужно хотя бы 3 "
                         "разных ракурса. Проверь видео и попробуй уменьшить --step.")
    return size, observations, example


def save_image(path, image):
    # Запись через pathlib поддерживает кириллицу в пути на Windows.
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Не удалось закодировать {path}")
    path.write_bytes(encoded.tobytes())


def calibrate(args):
    size, pixels, frame = collect_frames(args.video, args.step)
    # Одним и тем же 49 точкам доски в каждом кадре соответствуют новые пиксели.
    world = [board_points(args.square_mm)] * len(pixels)
    rms, K, D, rotations, translations = cv2.calibrateCamera(
        world, pixels, size, None, None,
        # Края кадра слабо покрыты узлами. Ограничиваем радиальную модель членом k1.
        flags=cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
    )
    if not np.isfinite(rms):
        raise ValueError("Не удалось оценить параметры. Проверь разнообразие ракурсов.")
    print(f"Кадров: {len(pixels)}\nK =\n{K}\nD = {D}\nОшибка RMS: {rms:.3f} пикс.")

    # Первый способ исправления сохраняет исходную матрицу камеры.
    maps = cv2.initUndistortRectifyMap(K, D, None, K, size, cv2.CV_16SC2)
    remapped = cv2.remap(frame, *maps, interpolation=cv2.INTER_LINEAR)

    # Второй способ сохраняет всё поле зрения. Рамка выделяет полезную область.
    new_K, (x, y, w, h) = cv2.getOptimalNewCameraMatrix(K, D, size, 1, size)
    corrected = cv2.undistort(frame, K, D, None, new_K)
    if w and h:
        cv2.rectangle(corrected, (x, y), (x+w-1, y+h-1), (0, 0, 255), 2)

    marked = cv2.drawChessboardCorners(frame.copy(), PATTERN, pixels[0], True)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    save_image(out / "01_corners.png", marked)
    save_image(out / "02_remap.png", remapped)
    save_image(out / "03_undistort.png", corrected)
    data = dict(square_mm=args.square_mm, image_size=size, frames=len(pixels),
                rms_px=rms, K=K.tolist(), D=D.flatten().tolist(),
                rvecs=np.array(rotations).reshape(-1, 3).tolist(),
                tvecs_mm=np.array(translations).reshape(-1, 3).tolist())
    (out / "calibration.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Результаты: {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Путь к видео с доской")
    parser.add_argument("--square-mm", type=float, required=True, help="Сторона клетки в мм")
    parser.add_argument("--step", type=int, default=50, help="Шаг отбора кадров (по умолчанию 50)")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    if args.step < 1 or not np.isfinite(args.square_mm) or args.square_mm <= 0:
        parser.error("Шаг и размер клетки должны быть положительными.")
    try:
        calibrate(args)
    except (ValueError, OSError, cv2.error) as error:
        parser.error(str(error))


