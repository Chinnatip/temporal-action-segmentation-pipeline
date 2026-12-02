"""Convert the labeled MultiSports football release to single-label TAS windows."""
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path, PurePosixPath
import pickle
import random
import re
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory

import av
import numpy as np

from scripts.tas_benchmark import runs, save

DATASET = "MCG-NJU/SportsAction"
REVISION = "01600ce7eabbf42a5ee7c82b82f49a11597b3a5f"
FPS = 25


class AnnotationUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {("numpy", "ndarray"), ("numpy", "dtype")}:
            return getattr(np, name)
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name in {"_reconstruct", "scalar"}:
            from numpy._core import multiarray

            return getattr(multiarray, name)
        raise pickle.UnpicklingError(f"Unexpected annotation type: {module}.{name}")


def download(source):
    from huggingface_hub import hf_hub_download

    source = Path(source)
    paths = []
    for name in ("multisports_GT.pkl", "football.tar"):
        local = source / name
        if local.is_file():
            paths.append(local)
        else:
            paths.append(Path(hf_hub_download(
                DATASET, f"data/trainval/{name}", repo_type="dataset", revision=REVISION
            )))
    return paths


def source_id(video):
    match = re.fullmatch(r"football/(.+)_c\d+", video)
    if match is None:
        raise ValueError(f"Cannot identify source video: {video}")
    return match[1]


def plan(annotation, seed=42, window_seconds=60):
    with Path(annotation).open("rb") as file:
        gt = AnnotationUnpickler(file).load()
    labels = ["background"] + [label for label in gt["labels"] if label.startswith("football ")]
    label_ids = {i: labels.index(label) for i, label in enumerate(gt["labels"]) if label in labels[1:]}
    videos = sorted({video for key in ("train_videos", "test_videos")
                     for split in gt[key] for video in split if video.startswith("football/")})
    windows = defaultdict(list)
    overlap_frames = window_count = dropped_windows = 0
    class_frames = Counter()
    for video in videos:
        frame_count = gt["nframes"][video]
        active = np.zeros((len(labels), frame_count), dtype=bool)
        for label_idx, tubes in gt["gttubes"][video].items():
            for tube in tubes:
                indices = tube[:, 0].astype(int) - 1
                if np.any((indices < 0) | (indices >= frame_count)):
                    raise ValueError(f"Annotation frame out of bounds: {video}")
                active[label_ids[label_idx], indices] = True
        for label, flags in zip(labels[1:], active[1:]):
            class_frames[label] += int(flags.sum())
        conflict = active.sum(axis=0) > 1
        overlap_frames += int(conflict.sum())
        for start in range(0, frame_count, FPS * window_seconds):
            end = min(frame_count, start + FPS * window_seconds)
            window_count += 1
            if conflict[start:end].any():
                dropped_windows += 1
                continue
            sequence = active[:, start:end].argmax(axis=0)
            clip_id = f"{PurePosixPath(video).name}_{start:05}"
            spans = [[a / FPS, b / FPS, labels[label]] for a, b, label in runs(sequence, True)]
            windows[video].append((start, end, {
                "id": clip_id, "source": source_id(video), "video": f"clips/{clip_id}.mp4",
                "duration": (end - start) / FPS, "segments": spans,
            }))
    grouped = Counter(row["source"] for batch in windows.values() for _, _, row in batch)
    sources = sorted(grouped)
    if len(sources) < 2:
        raise ValueError("Need at least two eligible source videos")
    random.Random(seed).shuffle(sources)
    counts = np.cumsum([grouped[source] for source in sources])
    boundary = 1 + int(np.argmin(abs(counts[:-1] - 0.2 * counts[-1])))
    test_sources = set(sources[:boundary])
    split_counts = Counter()
    for batch in windows.values():
        for _, _, row in batch:
            row["split"] = "test" if row["source"] in test_sources else "train"
            split_counts[row["split"]] += 1
    return labels, windows, {
        "annotated_football_clips": len(videos), "all_windows": window_count,
        "dropped_overlapping_windows": dropped_windows, "overlapping_frames": overlap_frames,
        "source_label_frames": dict(class_frames), "split_windows": dict(split_counts),
        "split_sources": {"test": boundary, "train": len(sources) - boundary},
    }


def encode(archive, members, ffmpeg, destination):
    temporary = destination.with_suffix(".tmp.mp4")
    first = next(members)
    codec = "png" if first.name.lower().endswith(".png") else "mjpeg"
    command = [ffmpeg, "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate", str(FPS),
               "-c:v", codec, "-i", "-", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
               "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(temporary)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            for member in chain((first,), members):
                with archive.extractfile(member) as frame:
                    shutil.copyfileobj(frame, process.stdin)
            process.stdin.close()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
            temporary.replace(destination)
        except BaseException:
            process.kill()
            process.wait()
            temporary.unlink(missing_ok=True)
            raise


def prepare(annotation, football_tar, root, ffmpeg, seed=42):
    root = Path(root)
    labels, windows, eda = plan(annotation, seed)
    destination = root / "clips"
    destination.mkdir(parents=True, exist_ok=True)
    save(root / "dataset_eda.json", eda)
    rows = []
    with tarfile.open(football_tar, "r:") as archive:
        frames = defaultdict(dict)
        videos = {}
        lookup = {PurePosixPath(video).name: video for video in windows}
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile():
                continue
            if path.suffix.lower() == ".mp4" and path.stem in lookup:
                video = lookup[path.stem]
                if video in videos:
                    raise ValueError(f"Duplicate archive video: {member.name}")
                videos[video] = member
                continue
            if path.parent.name not in lookup:
                continue
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            match = re.search(r"(\d+)$", path.stem)
            if match:
                video = lookup[path.parent.name]
                index = int(match[1])
                if index in frames[video]:
                    raise ValueError(f"Duplicate archive frame: {member.name}")
                frames[video][index] = member
        for video, batch in windows.items():
            if video in videos:
                rows.extend(prepare_video(archive, videos[video], batch, root, ffmpeg))
                continue
            by_number = frames[video]
            if not by_number or min(by_number) not in {0, 1}:
                raise ValueError(f"Unexpected archive frame layout for {video}")
            offset = min(by_number)
            for start, end, row in batch:
                target = root / row["video"]
                if not target.is_file():
                    encode(archive, (by_number[i + offset] for i in range(start, end)), ffmpeg, target)
                rows.append(row)
    manifest = root / "manifest.json"
    save(manifest, {"labels": labels, "videos": rows})
    return manifest


def prepare_video(archive, member, batch, root, ffmpeg):
    pending = [(start, end, row) for start, end, row in batch
               if not (root / row["video"]).is_file()]
    if pending:
        with TemporaryDirectory(dir=root) as directory:
            source = Path(directory) / "source.mp4"
            with archive.extractfile(member) as stream, source.open("wb") as file:
                shutil.copyfileobj(stream, file)
            with av.open(str(source)) as container:
                if container.streams.video[0].average_rate != FPS:
                    raise ValueError(f"Unexpected source frame rate: {member.name}")
            for start, end, row in pending:
                target = root / row["video"]
                temporary = Path(directory) / "window.mp4"
                subprocess.run([
                    ffmpeg, "-loglevel", "error", "-y", "-i", str(source), "-an",
                    "-vf", f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS",
                    "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(temporary),
                ], check=True)
                with av.open(str(temporary)) as container:
                    if container.streams.video[0].frames != end - start:
                        raise ValueError(f"Unexpected output frame count: {row['id']}")
                temporary.replace(target)
    return [row for _, _, row in batch]
