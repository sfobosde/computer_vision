from pathlib import Path

from PIL import Image
from ultralytics import YOLO

project = Path(__file__).resolve().parents[1]
frames = sorted((project / "pilot").glob("*.png"))
if not frames:
    raise SystemExit("Put one or more PNG images in the pilot folder first.")

model = YOLO(str(project / "models" / "yolo11n.pt"))
car_class = next(index for index, name in model.names.items() if name == "car")

for frame in frames:
    with Image.open(frame) as image:
        result = model.predict(image.convert("RGB"), classes=[car_class], device=0, verbose=False)[0]
    output = project / "results" / f"{frame.stem}_yolo.jpg"
    Image.fromarray(result.plot()[:, :, ::-1]).save(output)
    print(f"{frame.name}: {len(result.boxes)} car detections -> {output.name}")
