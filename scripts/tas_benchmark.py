"""Fixed-label TAS pilot. Times are half-open and scored on a shared grid."""
import json
import re
from itertools import groupby
from pathlib import Path

import numpy as np

MODELS = {"qwen": "Qwen/Qwen3.5-4B", "timelens": "MCG-NJU/TimeLens2-4B"}


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False))


def load_dataset(path):
    path = Path(path)
    data = json.loads(path.read_text())
    labels = data["labels"]
    if not labels or labels[0] != "background" or len(labels) != len(set(labels)):
        raise ValueError("Use a unique label list starting with background")
    seen = set()
    for row in data["videos"]:
        if (row["id"] in seen or not re.fullmatch(r"[A-Za-z0-9_-]+", row["id"])
                or row["split"] not in {"train", "test"}):
            raise ValueError(f"Invalid ID or split: {row}")
        seen.add(row["id"])
        row["video"] = str((path.parent / row["video"]).resolve())
        if not Path(row["video"]).is_file():
            raise FileNotFoundError(row["video"])
        previous = 0
        for a, b, label in row["segments"]:
            if label not in labels or not previous <= a < b <= row["duration"]:
                raise ValueError(f"Invalid annotation for {row['id']}: {(a,b,label)}")
            previous = b
        if not np.isfinite(row["duration"]) or row["duration"] <= 0:
            raise ValueError("Invalid duration")
    return data


def response_json(text):
    body = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    for match in re.finditer(r"[\[{]", body):
        try:
            return json.JSONDecoder().raw_decode(body[match.start():])[0]
        except json.JSONDecodeError:
            continue
    raise ValueError("No JSON in model response")


def spans(value, label, duration):
    if not isinstance(value, list):
        raise ValueError("Expected a JSON array")
    rows = []
    for item in value:
        if label is None and isinstance(item, dict):
            for start, end in (("start_seconds", "end_seconds"),
                               ("start_time", "end_time"), ("start", "end")):
                if start in item and end in item and "label" in item:
                    item = [item[start], item[end], item["label"]]
                    break
        size = 2 if label is not None else 3
        if not isinstance(item, list) or len(item) != size:
            raise ValueError(f"Malformed span: {item}")
        a, b = map(float, item[:2])
        if not np.isfinite([a, b]).all() or not 0 <= a < b <= duration + 0.1:
            raise ValueError(f"Invalid timestamps: {item}")
        a, b = min(a, duration), min(b, duration)
        if a < b:
            rows.append([a, b, label if label is not None else item[2]])
    return rows


def timeline(segments, labels, duration, fps):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Evaluation FPS must be positive")
    t = np.arange(0, duration, 1 / fps)
    output, best = np.zeros(len(t), dtype=int), np.full(len(t), -np.inf)
    for a, b, label in sorted(segments, key=lambda x: labels.index(x[2])):
        # Prefer the interval whose center is closest relative to its length.
        score = 1 - np.abs(t - (a + b) / 2) / ((b - a) / 2)
        select = (a <= t) & (t < b) & (score > best)
        output[select], best[select] = labels.index(label), score[select]
    return output


def checked_spans(raw, label, duration, labels):
    parsed = spans(response_json(raw), label, duration)
    if any(item[2] not in labels for item in parsed):
        raise ValueError("Unknown action label")
    return parsed


def infer(dataset, name, output, video_fps=1, *, revision=None, resume=False,
          max_pixels=None, record_parse_failures=False):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    from transformers.video_utils import load_video

    if not torch.cuda.is_available():
        raise RuntimeError("Run VLM inference on the CUDA workstation")
    model_id = MODELS[name]
    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = {}
    failures = []
    labels = dataset["labels"]
    for row in dataset["videos"]:
        duration = row["duration"]
        if duration > 60:
            raise ValueError("Pilot accepts clips of at most 60 seconds. Prepare shorter annotated clips.")
        jobs = [(None, f"Label this video only using {labels}. Return a JSON array of "
                       "[start_seconds,end_seconds,label] entries. Use non-overlapping intervals and include background.")]
        if name == "timelens":
            jobs = [(label, f'Given the query: "{label.replace("_", " ")}", return ALL time spans (in seconds) '
                            'where the query is relevant. Output a JSON array of [start,end] pairs. '
                            'Return [] if the action is absent.') for label in labels[1:]]
        frames = None
        result[row["id"]] = []
        for number, (label, prompt) in enumerate(jobs):
            raw_path = output / f"{row['id']}_{number}.txt"
            if resume and raw_path.is_file():
                try:
                    parsed = checked_spans(raw_path.read_text(encoding="utf-8"), label, duration, labels)
                    result[row["id"]].extend(parsed)
                    continue
                except (TypeError, ValueError):
                    pass
            if frames is None:
                frames, metadata = load_video(row["video"], fps=video_fps, backend="pyav")
                video_kwargs = {"do_sample_frames": False}
                if name == "timelens" or max_pixels is not None:
                    from qwen_vl_utils.vision_process import smart_resize
                    from torchvision.transforms import InterpolationMode
                    from torchvision.transforms.functional import resize

                    height, width = frames.shape[1:3]
                    size = smart_resize(height, width, factor=32, min_pixels=32 * 32,
                                        max_pixels=max_pixels or 480 * 480)
                    frames = resize(torch.from_numpy(frames).permute(0, 3, 1, 2), size,
                                    interpolation=InterpolationMode.BICUBIC, antialias=True).float()
                    video_kwargs["do_resize"] = False
            messages = [{"role": "user", "content": [
                {"type": "video", "video": row["video"]},
                {"type": "text", "text": f"{prompt} Video duration: {duration:.3f} seconds."},
            ]}]
            template_kwargs = {"enable_thinking": False} if name == "qwen" else {}
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, **template_kwargs
            )
            inputs = processor(
                text=text, videos=[frames], video_metadata=[metadata],
                return_tensors="pt", **video_kwargs,
            )
            inputs = inputs.to(model.device)
            if "pixel_values_videos" not in inputs:
                raise RuntimeError(f"{model_id} processor did not produce video inputs")
            with torch.inference_mode():
                tokens = model.generate(**inputs, max_new_tokens=700, do_sample=False)
            raw = processor.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            temporary = raw_path.with_suffix(".tmp")
            temporary.write_text(raw, encoding="utf-8")
            temporary.replace(raw_path)
            try:
                result[row["id"]].extend(checked_spans(raw, label, duration, labels))
            except (TypeError, ValueError) as exc:
                if not record_parse_failures:
                    raise
                failures.append({"clip": row["id"], "split": row["split"],
                                 "query": number, "label": label, "error": str(exc)})
    if record_parse_failures:
        save(output / "parse_failures.json", failures)
    save(output / "predictions.json", result)
    return result


def runs(sequence, ignore_background=False):
    result, start = [], 0
    for label, group in groupby(map(int, sequence)):
        end = start + sum(1 for _ in group)
        if not ignore_background or label != 0:
            result.append((start, end, label))
        start = end
    return result


def edit_score(a, b):
    previous = list(range(len(b) + 1))
    for i, label in enumerate(a, 1):
        current = [i]
        for j, other in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (label != other)))
        previous = current
    return 1 - previous[-1] / max(len(a), len(b), 1)


def evaluate(pairs):
    if not pairs:
        raise ValueError("No held-out clips")
    cuts = (.1, .25, .5)
    counts = np.zeros((len(cuts), 3))
    edits, ious, correct, total = [], [], 0, 0
    for pred, gt in pairs:
        if len(pred) != len(gt):
            raise ValueError("Prediction and ground-truth grids differ")
        correct += np.count_nonzero(pred == gt)
        total += len(gt)
        p, g = runs(pred, True), runs(gt, True)
        edits.append(edit_score([x[2] for x in p], [x[2] for x in g]))
        best_gt = np.zeros(len(g))
        matched = [set() for _ in cuts]
        for a, b, label in p:
            scores = [max(0, min(b, z) - max(a, s)) / (max(b, z) - min(a, s))
                      if label == other else 0 for s, z, other in g]
            if scores:
                best_gt = np.maximum(best_gt, scores)
            j = int(np.argmax(scores)) if scores else -1
            for i, threshold in enumerate(cuts):
                if j >= 0 and scores[j] >= threshold and j not in matched[i]:
                    matched[i].add(j)
                    counts[i, 0] += 1
                else:
                    counts[i, 1] += 1
        ious.extend(best_gt.tolist())
        for i, used in enumerate(matched):
            counts[i, 2] += len(g) - len(used)
    result = {"FrameAcc": 100 * correct / total, "Edit": 100 * np.mean(edits),
              "GT_best_mTIoU": 100 * np.mean(ious) if ious else None}
    for threshold, (tp, fp, fn) in zip(cuts, counts):
        result[f"F1@{int(threshold * 100)}"] = 200 * tp / max(2 * tp + fp + fn, 1)
    return result


def refine(train, test, classes, epochs=5, save_to=None):
    """Fit a small ASRF-inspired class/boundary model on frozen VLM label tracks."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    if not train or epochs < 1:
        raise ValueError("Refinement needs training videos and at least one epoch")
    torch.manual_seed(42)
    layers = [nn.Conv1d(classes, 32, 1), nn.ReLU()]
    for dilation in (1, 2, 4, 8):
        layers += [nn.Conv1d(32, 32, 3, dilation=dilation, padding=dilation), nn.ReLU()]
    model = nn.Sequential(*layers, nn.Conv1d(32, classes + 1, 1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)

    def features(labels):
        return F.one_hot(torch.as_tensor(labels).long(), classes).T[None].float()

    losses = []
    for _ in range(epochs):
        epoch_loss = 0
        for pred, gt in train:
            target = torch.as_tensor(gt).long()[None]
            boundary = F.pad((target[:, 1:] != target[:, :-1]).float(), (1, 0))
            x = features(pred)
            out = model(x)
            weight = (boundary.numel() - boundary.sum()) / boundary.sum().clamp_min(1)
            loss = F.cross_entropy(out[:, :classes] + x * 2, target)
            loss += .5 * F.binary_cross_entropy_with_logits(
                out[:, classes], boundary, pos_weight=weight.clamp(1, 10))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        losses.append(epoch_loss / len(train))
    if save_to:
        torch.save({"state_dict": model.state_dict(), "classes": classes}, save_to)
    refined = []
    with torch.inference_mode():
        for pred, gt in test:
            x = features(pred)
            out = model(x)[0]
            logits = out[:classes] + x[0] * 2
            probability = out[classes].sigmoid().numpy()
            peaks = np.flatnonzero((probability[1:-1] >= .5)
                                  & (probability[1:-1] > probability[:-2])
                                  & (probability[1:-1] >= probability[2:])) + 1
            if not len(peaks):
                refined.append((logits.argmax(0).numpy(), gt))
                continue
            edges = [0, *peaks.tolist(), len(pred)]
            labels = np.zeros(len(pred), dtype=int)
            for a, b in zip(edges, edges[1:]):
                labels[a:b] = int(logits[:, a:b].mean(1).argmax())
            refined.append((labels, gt))
    return refined, losses


def dataset_pairs(dataset, predictions, fps, split):
    labels = dataset["labels"]
    return [(timeline(predictions[row["id"]], labels, row["duration"], fps),
             timeline(row["segments"], labels, row["duration"], fps))
            for row in dataset["videos"] if row["split"] == split]
