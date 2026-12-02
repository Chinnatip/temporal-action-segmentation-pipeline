from pathlib import Path
import json
import math
import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.tas_benchmark import evaluate, runs, timeline

parser = argparse.ArgumentParser(description="Plot MultiSports test-set predictions and temporal IoU.")
parser.add_argument("run", type=Path, help="MultiSports run directory")
root = parser.parse_args().run
def read(name):
    return json.loads((root / name).read_text(encoding="utf-8"))

metadata = read("manifest.json")
labels = metadata["labels"]
settings = read("settings.json")
fps = settings["eval_fps"]
test = [row for row in metadata["videos"] if row["split"] == "test"]
models = [("qwen", "Qwen3.5"), ("timelens", "TimeLens2")]
baseline = {model: read(f"{model}/predictions.json") for model, _ in models}
refined = {"qwen": read("qwen_refined.json")} if (root / "qwen_refined.json").exists() else {}
palette = ["#DDE4ED", "#CF5E49", "#4A86CF", "#66A56A", "#E8A13A", "#825FB3",
           "#DA6A9E", "#2F9D95", "#8C6D4C", "#9D415F", "#60749D", "#ABB551",
           "#CE876A", "#55888D", "#AF613A", "#96A6D5"]
assert len(labels) == len(palette)
ink, muted = "#152337", "#485972"
fontdir = Path("C:/Windows/Fonts")
def font(size, bold=False):
    path = fontdir / ("segoeuib.ttf" if bold else "segoeui.ttf")
    return ImageFont.truetype(str(path), size) if path.is_file() else ImageFont.load_default(size=size)

def hatch(draw, x0, y0, x1, y1):
    for x in range(x0 - (y1-y0), x1, 9):
        a = max(0, x0-x)
        b = min(y1-y0, x1-1-x)
        if a <= b:
            draw.line((x+a, y1-a, x+b, y1-b), fill="#2B3951", width=2)

for offset in range(0, len(test), 4):
    page = test[offset:offset+4]
    image = Image.new("RGB", (1280, 241 + 187 * len(page)), "#F8FAFD")
    draw = ImageDraw.Draw(image)
    draw.text((40, 28), "MultiSports football | Held-out timelines", fill=ink, font=font(39, True))
    draw.text((42, 79), f"Test clips {offset+1}–{offset+len(page)} of {len(test)}   /   Hatched = incorrect label", fill=muted, font=font(22))
    for i, label in enumerate(labels):
        x, y = 42+(i%4)*300, 124+(i//4)*26
        draw.rectangle((x, y+4, x+23, y+20), fill=palette[i])
        draw.text((x+31, y), label.removeprefix("football ").capitalize(), fill=ink, font=font(18))
    left, right = 282, 1225
    max_duration = math.ceil(max(row["duration"] for row in test) / 5) * 5
    for i, row in enumerate(page):
        clip = row["id"]
        y = 233 + 187*i
        gt = timeline(row["segments"], labels, row["duration"], fps)
        tracks = [("Ground truth", gt)]
        for model, title in models:
            tracks.append((title, timeline(baseline[model][clip], labels, row["duration"], fps)))
            if model in refined:
                tracks.append((title + " + refiner", np.asarray(refined[model][clip])))
        draw.line((42,y,1225,y), fill="#CED8E5")
        draw.text((42,y+6), f"{clip}  /  {row['duration']:.2f} s", fill=ink, font=font(20,True))
        def x_at(seconds):
            return round(left + (right-left)*seconds/max_duration)
        for j, (title, values) in enumerate(tracks):
            ty = y+34+j*24
            draw.text((42, ty-2),title, fill=ink, font=font(17, j==0))
            if j:
                draw.text((226, ty),f"{np.mean(values==gt):.0%}",fill=muted,font=font(15))
            for a,b,label in runs(values):
                x0, x1 = x_at(a/fps), x_at(min(row["duration"], b/fps))
                if x1 > x0:
                    draw.rectangle((x0,ty,x1-1,ty+17), fill=palette[label])
            if j:
                for a,b,wrong in runs(values!=gt):
                    if wrong:
                        hatch(draw,x_at(a/fps),ty,x_at(min(row["duration"],b/fps)),ty+17)
        ay = y+155
        draw.line((left,ay,right,ay), fill=muted)
        for sec in range(0,max_duration+1,5):
            x=x_at(sec)
            draw.line((x,ay,x,ay+5), fill=muted)
            draw.text((x,ay+6), f"{sec} s" if sec==max_duration else str(sec), fill=muted, font=font(15), anchor="mt")
    path=root / f"timeline-test-{offset//4+1}.png"
    image.save(path)
    with Image.open(path) as check:
        check.verify()
    print(path)


def plot_iou():
    image = Image.new("RGB", (1280, 176 + 50 * len(test)), "#F8FAFD")
    draw = ImageDraw.Draw(image)
    draw.text((40, 29), "Temporal IoU by test clip", fill=ink, font=font(40, True))
    draw.text((42, 79), "Mean best same-class IoU over ground-truth actions. Misses score zero.", fill=muted, font=font(21))
    colors = ["#436DB2", "#E08042"]
    left, right = 360, 1220
    for j, (_, label) in enumerate(models):
        x = 42+j*190
        draw.rectangle((x,124,x+23,141), fill=colors[j])
        draw.text((x+31,120),label,fill=ink,font=font(18))
    for i, row in enumerate(test):
        y = 157+50*i
        draw.line((42,y,1220,y), fill="#CED8E5")
        draw.text((42,y+14),row["id"],fill=ink,font=font(17))
        gt = timeline(row["segments"], labels, row["duration"], fps)
        for j,(model, _) in enumerate(models):
            pred = timeline(baseline[model][row["id"]], labels, row["duration"], fps)
            value = evaluate([(pred, gt)])["GT_best_mTIoU"]
            ty = y+5+j*21
            length = round((right-left)*(value or 0)/100)
            if length:
                draw.rectangle((left,ty,left+length,ty+13),fill=colors[j])
            label = "N/A" if value is None else f"{value:.1f}%"
            draw.text((min(left+length+6,right-56),ty-2),label,fill=ink,font=font(16))
    path = root / "iou-by-clip.png"
    image.save(path)
    print(path)


plot_iou()
