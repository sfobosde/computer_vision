import json, shutil, sys
from pathlib import Path
from ultralytics import YOLO

project = Path(sys.argv[1])
first = project / "results/experiment-01"
root = project / "results/experiment-02"
root.mkdir(exist_ok=True)
weights = project / "models/yolo11n.pt"
settings = json.loads((first / "settings.json").read_text())
pilot = project / "pilot/experiment-01"
summer = sorted((pilot / "01_train_summer").glob("*.png"))
winter = sorted((pilot / "03_test_winter").glob("*.png"))
test = sorted((pilot / "02_train_winter").glob("*.png"))
assert (len(summer), len(winter), len(test)) == (16, 12, 8)
scores = {}
def prepare(name, frames, target_class=0):
    images = root / "images" / name
    labels = root / "labels" / name
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    for image in frames:
        shutil.copy2(image, images / image.name)
        label = image.with_suffix(".txt")
        rows = label.read_text().splitlines()
        (labels / label.name).write_text("".join(f"{target_class} {row.split(maxsplit=1)[1]}\n" for row in rows))
    return f"images/{name}"

def config(name, train, val, names):
    output = root / f"{name}.yaml"
    output.write_text(json.dumps(dict(path=root.as_posix(), train=train, val=val, names=names), ensure_ascii=False), encoding="utf8")
    return str(output)

def evaluate(name, model, config_path, **kwargs):
    result = model.val(data=config_path, imgsz=640, batch=4, workers=0, device=0,
                       plots=False, project=str(root/"runs"), name=name, **kwargs)
    scores[name] = dict(AP50=float(result.box.map50), AP50_95=float(result.box.map))
    (root/"scores.json").write_text(json.dumps(scores, indent=2))

model = YOLO(str(weights))
car = next(i for i, name in model.names.items() if name=="car")
baseline = prepare("baseline_test", test, car)
evaluate("pretrained", model, config("baseline_test", baseline, baseline, model.names), classes=[car])
winter_four = [winter[i] for i in (1,4,7,10)]
test_path = prepare("winter_test", test)
train_path = prepare("summer_winter", summer[:12]+winter_four)
# The summer-only training data and settings are identical to part 1.
summer_weights = first/"runs/summer_only/weights/last.pt"
evaluate("summer_only", YOLO(str(summer_weights)), config("summer_only_test", test_path, test_path, ["car"]))
model = YOLO(str(weights))
model.train(data=config("summer_winter", train_path, train_path, ["car"]),
            project=str(root/"runs"), name="summer_winter", **settings)
evaluate("summer_winter", YOLO(str(model.trainer.last)), config("summer_winter_test", train_path, test_path, ["car"]))
count = sum(len(f.with_suffix(".txt").read_text().splitlines()) for f in test)
lines = [
    "", "## Часть 2. Смена зимней поездки", "",
    f"Тест — {len(test)} кадров и {count} автомобилей из первой зимней поездки. Для смешанного обучения использованы те же 12 летних кадров и 4 кадра из второй зимней поездки.",
    "Для варианта на 16 летних кадрах повторно оценены веса из первой части. Обучающие данные и настройки этого варианта идентичны.",
    "Смешанный вариант заново дообучен с исходных весов и настройками первой части.",
    "", "Зимние кадры для обучения: " + ", ".join(f.name for f in winter_four) + ".", "",
    "| Вариант | AP50 | AP50–95 |", "|---|---:|---:|",
]
for key, label in (("pretrained","Исходная YOLO11n"),("summer_only","16 летних"),("summer_winter","12 летних + 4 зимних")):
    row = scores[key]
    lines.append(f"| {label} | {row['AP50']:.2%} | {row['AP50_95']:.2%} |")
delta=100*(scores["summer_winter"]["AP50_95"]-scores["summer_only"]["AP50_95"])
lines.extend(["",f"Разница смешанного и летнего вариантов по AP50–95: {delta:+.2f} п. п.",
              "Одна летняя и две зимние поездки, один seed. Результаты не дают оценки качества на новых летних поездках.",
              "Конфигурации и метрики находятся в results/experiment-02. Веса летнего варианта находятся в results/experiment-01.", ""])
with (project/"Журнал исследования.md").open("a", encoding="utf8") as file:
    file.write("\n".join(lines))
print(json.dumps(scores),flush=True)
