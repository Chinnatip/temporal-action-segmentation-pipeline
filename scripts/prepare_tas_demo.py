"""Create a deterministic video dataset with exact labels for pipeline checks."""
import argparse
import json
import subprocess
from pathlib import Path


def prepare(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    labels = ["background", "red square moves right", "blue square moves down"]
    videos = []
    for i in range(6):
        clip = f"demo_{i}.mp4"
        a, b, c, d = 1 + i * .2, 4 + i * .2, 6 + i * .2, 10 + i * .2
        spans = [[a, b, labels[1]], [c, d, labels[2]]]
        if i % 2:
            spans = [[a, b, labels[2]], [c, d, labels[1]]]
        graph = ";".join(f"[{j+1}:v]format=rgba[s{j}]" for j in range(len(spans)))
        previous = "[0:v]"
        for j, (start, end, label) in enumerate(spans):
            red = label == labels[1]
            xy = f"x='15+42*(t-{start})':y=80" if red else f"x=145:y='10+32*(t-{start})'"
            nxt = f"[v{j}]"
            graph += f";{previous}[s{j}]overlay={xy}:enable='gte(t,{start})*lt(t,{end})'{nxt}"
            previous = nxt
        inputs = ["-f", "lavfi", "-i", "color=gray:s=320x240:r=10:d=12"]
        for _, _, label in spans:
            color = "red" if label == labels[1] else "blue"
            inputs += ["-f", "lavfi", "-i", f"color={color}:s=40x40:r=10:d=12"]
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inputs, "-filter_complex_threads", "1",
                        "-filter_complex", graph, "-map", previous, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", str(root / clip)], check=True)
        videos.append({"id": f"demo_{i}", "video": clip, "duration": 12,
                       "split": "train" if i < 4 else "test", "segments": spans})
    path = root / "manifest.json"
    path.write_text(json.dumps({"labels": labels, "videos": videos}, indent=2))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(prepare(parser.parse_args().output))
