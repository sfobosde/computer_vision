from pathlib import Path
import math
import tkinter as tk
from tkinter import filedialog, messagebox

pilot = Path(__file__).resolve().parents[1] / "pilot"
root = tk.Tk()
root.title("Разметка автомобилей для YOLO")
image = None
boxes = []
start = None
draft = None
path = None
canvas = tk.Canvas(root, width=960, height=540, background="#222222")
canvas.pack()
status = tk.StringVar(value="Открой PNG из папки pilot.")
tk.Label(root, textvariable=status).pack(pady=8)

def redraw():
    canvas.delete("box")
    for box in boxes:
        canvas.create_rectangle(*box, outline="#00ed91", width=2, tags="box")

def open_image():
    global image, path, scale, width, height, start, draft
    selected = filedialog.askopenfilename(initialdir=pilot, filetypes=[("PNG", "*.png")])
    if not selected:
        return
    original = tk.PhotoImage(file=selected)
    width, height = original.width(), original.height()
    scale = max(1, math.ceil(max(width / 960, height / 540)))
    image = original.subsample(scale)
    path = Path(selected)
    start = draft = None
    boxes.clear()
    label = path.with_suffix(".txt")
    if label.exists():
        for row in label.read_text().splitlines():
            _, x, y, w, h = map(float, row.split())
            boxes.append(((x - w / 2) * width / scale, (y - h / 2) * height / scale,
                          (x + w / 2) * width / scale, (y + h / 2) * height / scale))
    canvas.delete("all")
    canvas.create_image(0, 0, anchor="nw", image=image)
    redraw()
    status.set(path.name)

def point(event):
    return max(0, min(event.x, width / scale)), max(0, min(event.y, height / scale))

def press(event):
    global start, draft
    if image is not None:
        start = point(event)
        draft = canvas.create_rectangle(*start, *start, outline="#ffdc60", width=2)

def move(event):
    if start is not None:
        canvas.coords(draft, *start, *point(event))

def release(event):
    global start
    if start is None:
        return
    end = point(event)
    left, right = sorted((start[0], end[0]))
    top, bottom = sorted((start[1], end[1]))
    canvas.delete(draft)
    start = None
    if right - left >= 2 and bottom - top >= 2:
        boxes.append((left, top, right, bottom))
        redraw()

def undo():
    if boxes:
        boxes.pop()
        redraw()

def save():
    if path is None:
        return
    label = path.with_suffix(".txt")
    if label.exists() and not messagebox.askyesno("Сохранение", f"Заменить {label.name}?"):
        return
    rows = []
    for left, top, right, bottom in boxes:
        x = (left + right) * scale / (2 * width)
        y = (top + bottom) * scale / (2 * height)
        w = (right - left) * scale / width
        h = (bottom - top) * scale / height
        rows.append(f"0 {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n")
    label.write_text("".join(rows), encoding="ascii")
    status.set(f"Сохранено: {label.name} · рамок: {len(rows)}")

buttons = tk.Frame(root)
buttons.pack(pady=8)
for caption, action in [("Открыть PNG", open_image), ("Убрать последнюю рамку", undo), ("Сохранить", save)]:
    tk.Button(buttons, text=caption, command=action).pack(side="left", padx=4)
canvas.bind("<ButtonPress-1>", press)
canvas.bind("<B1-Motion>", move)
canvas.bind("<ButtonRelease-1>", release)
root.mainloop()
