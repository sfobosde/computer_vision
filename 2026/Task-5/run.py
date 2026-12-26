"""ПЗ 5. Визуализация Садекова и статистика за каждый ролик."""
import csv
import os
from collections import Counter
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent
(ROOT / ".config").mkdir(exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".config"))
os.environ.setdefault("YOLO_OFFLINE", "true")
from Module_6 import scale_fruit as fruit


def analyze(model, video, folder):
    cap = cv2.VideoCapture(str(video))
    writer = None
    leaders, appearances, totals = Counter(), Counter(), Counter()
    frames = 0
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Не читается {video}")
        folder.mkdir(parents=True, exist_ok=True)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        writer = cv2.VideoWriter(str(folder / "detections.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
        if not writer.isOpened():
            raise ValueError("Не удалось создать видео")
        with (folder / "frames.csv").open("w", newline="", encoding="utf-8-sig") as file:
            table = csv.writer(file)
            table.writerow(["frame", "boxes", "class1", "pct1", "class2", "pct2", "class3", "pct3"])
            while ok:
                result = model.predict(frame, conf=fruit.CONF, verbose=False)[0]
                found = fruit.detections(result)
                ranked = fruit.top_classes(found)
                row = [frames, len(found)]
                for name, share in ranked:
                    row.extend([name, round(100 * share, 2)])
                    appearances[name] += 1
                table.writerow(row + [""] * (8 - len(row)))
                if ranked:
                    leaders[ranked[0][0]] += 1
                counts = Counter(name for _, _, name in found)
                for name, count in counts.items():
                    totals[name] += count / len(found)
                view = fruit.draw_frame(frame, found)
                writer.write(view)
                if frames % round(max(1, fps)) == 0:
                    (folder / f"frame_{frames:04}.jpg").write_bytes(cv2.imencode(".jpg", view)[1].tobytes())
                frames += 1
                ok, frame = cap.read()
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        table = csv.writer(file)
        table.writerow(["class", "mean_pct", "frames_top3", "frames_first", "frames_total"])
        for name, total in totals.most_common():
            table.writerow([name, round(100 * total / frames, 2), appearances[name], leaders[name], frames])
    print(video.name, frames, "кадров. Лидеры по числу кадров:", leaders.most_common(3))


if __name__ == "__main__":
    os.chdir(ROOT)
    videos = [Path(f"data/weighing_assistant_{i}.mp4") for i in (2, 3)]
    if all(Path(f"data/{i}.mp4").is_file() for i in (1, 2)):
        videos = [Path("data/1.mp4"), Path("data/2.mp4")]
    for video in videos:
        fruit.require_video(video)
    if not Path("weights/yolo11s.pt").is_file():
        raise SystemExit("Загрузи weights/yolo11s.pt согласно README.md")
    model = fruit.load_detector("yolo11s.pt")
    if all(Path(f"data/{i}.mp4").is_file() for i in (1, 2)):
        videos = [Path("data/1.mp4"), Path("data/2.mp4")]
    for video in videos:
        analyze(model, video, Path("results") / video.stem)


