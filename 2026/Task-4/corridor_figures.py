"""Снимки для отчёта. Используются исходные функции Module_5."""
import os
from unittest.mock import patch
import cv2 as cv
import numpy as np
from run import ROOT, ruler, vp

os.chdir(ROOT)
# В Windows используем системный Arial вместо отсутствующего шрифта macOS.
from PIL import ImageFont
ImageFont.load_default = lambda *a, **kw: ImageFont.truetype("arial.ttf", 18)
frames = []
# Воспроизводим клик в исходном окне. При паузе скрипт повторно рисует тот же кадр.
keys = iter([0]*150 + [32, ord("q")])
def pick(window, callback):
    callback(cv.EVENT_LBUTTONDOWN, 370, 1221, 0, None)

with patch("sys.argv", ["ground_ruler.py", "--video", "work/still.avi",
                        "--calib", "phone.yml", "--height", "1.00"]),      patch.object(cv,"namedWindow"), patch.object(ruler,"set_window_title"),      patch.object(cv,"setMouseCallback",pick), patch.object(cv,"waitKey",lambda _: next(keys)),      patch.object(cv,"imshow",lambda name,img: frames.__setitem__(slice(None), [img])),      patch.object(ruler,"ground_distance",wraps=ruler.ground_distance) as measure:


    ruler.main()
    cv.imwrite("results/still/ruler_module5.png",frames[0])
    args = measure.call_args.args
    print(args, ruler.ground_distance(*args))
    for delta in [-1,0,1]:
        print(ruler.ground_distance(370,1221,args[2]+np.deg2rad(delta),1,args[-1]))

cal = ruler.read_storage("phone.yml")
for scene in ["still","move"]:
    path = "results/"+scene+"/"
    img = cv.imread(path+"corrected.png")
    h,w = img.shape[:2]
    K,_ = cv.getOptimalNewCameraMatrix(cal["K"],cal["D"],(w,h),0)
    lines = vp.GetLines(img)
    point = vp.GetVanishingPoint(lines)
    pitch, rotation = vp.view_angles(*point,K)
    print(scene,point,pitch,rotation)
    for line in lines:
        cv.line(img,tuple(line[:2]),tuple(line[2:4]),(0,255,0),2)
    cv.circle(img,tuple(map(int,point)),5,(0,0,255),-1)
    img = vp.draw_angles(img,[f"тангаж {pitch:+.1f}°",f"вращение {rotation:+.1f}°"])
    cv.imwrite(path+"angles_module5.png",img)

