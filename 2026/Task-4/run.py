"""Линейка на плоскости пола и оценка точки схода по Module_5."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "vendor" / folder) for folder in ("Module_5", "srccam")]
import ground_ruler as ruler
import vanishing_point as vp


def find_lines(image):
    # Параметры Module_5. Расширяем тип координат до вычисления наклона,
    # чтобы вертикальные отрезки не вызывали переполнение int32.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 40, 255)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 50, minLineLength=15)
    return [] if lines is None else vp.FilterLines(lines.astype(np.int64))

def read_video(name):
    if name == "tram":
        path = Path("data/city/trm.169.007.avi")
    else:
        matches = [p for p in Path("data/corridor").iterdir()
                   if p.stem.lower() == name and p.suffix.lower() in (".avi", ".mov", ".mp4")]
        if len(matches) != 1:
            raise ValueError(f"В data/corridor нужен один файл {name}.mp4, MOV или AVI")
        path = matches[0]
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Не удалось открыть {path}")
    if name == "tram" or path.suffix.lower() == ".avi":
        return cap
    Path("work").mkdir(exist_ok=True)
    target = f"work/{name}.avi"
    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise ValueError("Нет кадров")
    writer = cv2.VideoWriter(target, cv2.VideoWriter_fourcc(*"MJPG"),
                             cap.get(cv2.CAP_PROP_FPS), frame.shape[1::-1])
    try:
        if not writer.isOpened():
            raise ValueError("Ошибка создания AVI")
        while ok:
            writer.write(frame)
            ok, frame = cap.read()
    finally:
        writer.release()
        cap.release()
    return cv2.VideoCapture(target)


def click(frame):
    # Выбор точки на уже исправленном изображении, с учётом масштаба окна.
    h, w = frame.shape[:2]
    scale = min(1, 780 / h, 1200 / w)
    preview = cv2.resize(frame, None, fx=scale, fy=scale)
    point = []
    def select(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            point.extend([round(x / scale), round(y / scale)])
    cv2.imshow("Floor", preview)
    cv2.setMouseCallback("Floor", select)
    try:
        while not point:
            if cv2.waitKey(30) == 27 or cv2.getWindowProperty("Floor", 0) < 0:
                raise ValueError("Выбор отменён")
    finally:
        cv2.destroyAllWindows()
    return point


def analyze(args, cap, out):
    tram = args.scene == "tram"
    cal = ruler.read_storage("data/city/leftImage.yml" if tram else "phone.yml")
    K = cal["K"]
    if tram:
        camera = vp.Camera(vp.Calib(cal))
        reference = vp.view_angles(*vp.project_point(camera, (0, 1e6, 0)), K)
        marker = tuple(round(v) for v in vp.project_point(camera, (0, 100, 0)))
    rows, selected = [], None
    while True:
        ok, image = cap.read()
        if not ok:
            break
        i = len(rows)
        if not tram:
            if i == 0:
                size = image.shape[1::-1]
                if not np.isclose(size[0]/size[1], cal["size"][0]/cal["size"][1], rtol=.005):
                    raise ValueError("Проверь ориентацию и пропорции кадра относительно Task-1")
                original = ruler.scale_intrinsics(K, cal["size"], size)
                K, _ = cv2.getOptimalNewCameraMatrix(original, cal["D"], size, 0, size)
                maps = cv2.initUndistortRectifyMap(original, cal["D"], None, K, size, cv2.CV_16SC2)
            image = cv2.remap(image, *maps, cv2.INTER_LINEAR)
        lines = find_lines(image)
        point = vp.GetVanishingPoint(lines)
        row = dict(frame=i, lines=len(lines))
        rows.append(row)
        if point is None or not (0 <= point[0] < image.shape[1] and 0 <= point[1] < image.shape[0]):
            continue
        pitch, rotation = vp.view_angles(*point, K)
        row.update(x=point[0], y=point[1], pitch=pitch, rotation=rotation)
        if tram:
            row.update(pitch_error=pitch-reference[0], rotation_error=rotation-reference[1])
        if selected is None or abs(i-args.frame) < abs(selected[0]-args.frame):
            selected = i, image, lines, row
    if selected is None:
        raise ValueError("Нет точки схода в пределах кадра. Проверь видимость линий.")
    i, image, lines, row = selected
    fields = list(row)
    with (out / "frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    points = np.array([(r["x"], r["y"]) for r in rows if "x" in r])
    summary = dict(frames=len(rows), detected=len(points), median_xy=np.median(points, axis=0).tolist(),
                   std_xy=points.std(axis=0).tolist(), sample=row)
    frame = image.copy()
    ruler.draw_lines(frame, lines)
    xy = round(row["x"]), round(row["y"])
    cv2.circle(frame, xy, 6, (0, 0, 255), -1)
    notes = [f"Frame {i}    pitch {row['pitch']:+.2f} deg    rotation {row['rotation']:+.2f} deg"]
    if tram:
        summary["reference_deg"] = reference
        cv2.circle(frame, marker, 5, (255, 0, 0), -1)
        notes.append(f"Errors: {row['pitch_error']:+.2f} deg, {row['rotation_error']:+.2f} deg")
    cv2.imwrite(str(out / "angles.jpg"), ruler.draw_text(frame, notes, []))
    if not tram:
        cv2.imwrite(str(out / "corrected.png"), image)
        pitch = np.deg2rad(row["pitch"])
        frame = image.copy()
        labels = ruler.draw_ruler(frame, pitch, args.height, K)
        ruler.draw_horizon(frame, row["y"], row["x"])
        summary["height_m"] = args.height
        if args.scene == "still":
            x, y = args.point or click(image)
            if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
                raise ValueError("Точка вне кадра")
            distance = ruler.ground_distance(x, y, pitch, args.height, K)
            if distance is None:
                raise ValueError("Выбери точку пола ниже горизонта")
            delta = distance - args.tape
            summary.update(pixel=[x,y], distance_m=distance, tape_m=args.tape,
                           delta_m=delta, absolute_error_pct=100*abs(delta)/args.tape)
            cv2.circle(frame, (x, y), 6, (255, 50, 0), -1)
            notes.append(f"Floor {distance:.2f} m    tape {args.tape:.2f} m    delta {delta:+.2f} m")
        cv2.imwrite(str(out / "ruler.jpg"), ruler.draw_text(frame, notes, labels))
    text = json.dumps(summary, indent=2, default=float)
    (out / "summary.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["tram", "still", "move"])
    parser.add_argument("--frame", type=int, default=150)
    parser.add_argument("--height", type=float)
    parser.add_argument("--tape", type=float)
    parser.add_argument("--point", nargs=2, type=int)
    args = parser.parse_args()
    if args.scene != "tram" and not (args.height and args.height > 0):
        parser.error("Нужна высота объектива --height в метрах")
    if args.scene == "still" and not (args.tape and args.tape > 0):
        parser.error("Нужна дистанция по полу --tape в метрах")
    out = Path("results") / args.scene
    out.mkdir(parents=True, exist_ok=True)
    cap = read_video(args.scene)
    try:
        analyze(args, cap, out)
    finally:
        cap.release()

