# MultiSports football temporal action segmentation

This project compares frozen Qwen3.5-4B and TimeLens2-4B on football action timelines. Qwen predicts one timeline per clip. TimeLens2 searches each of the 15 football classes separately and runs inference only in the current protocol. The notebook also measures an optional ASRF-inspired refiner on Qwen predictions.

## Start here

1. Follow [instruction.md](instruction.md) to prepare the GPU environment and request access to MultiSports.
2. Run [qwen_asrf_vs_timelens2.ipynb](qwen_asrf_vs_timelens2.ipynb) from the repository root.
3. Use the generated metrics, confusion tables, and plots under `tas_runs/multisports/`.

We regroup the labeled MultiSports football release by source video into an approximately 80:20 split. We exclude fixed windows containing simultaneous distinct labels because the benchmark assigns one class per time point. With the pinned release and seed 42, 534 annotated source clips yield 551 candidate windows. The filter keeps 60 windows, with 49 for training and 11 for testing. This pilot describes that subset.

The completed Qwen baseline scored 59.05% frame accuracy and 0.17% GT-best mTIoU. Its five-epoch refiner predicted background at every test grid position, reaching the background-only accuracy of 72.62%. Both Qwen variants scored 0 at F1@50. See [inspiration.md](inspiration.md) for how to interpret these metrics and why both TimeLens2 and Qwen baselines are retained.

The earlier synthetic generator and [football Qwen + SAM 3 demo](qwen35_sam3_video_segmentation.ipynb) are separate workflows. Generated videos, checkpoints, and experiment output stay under Git ignore.

## Completed inference comparison

TimeLens2 completed all 900 queries. On the 11 held-out windows, it scored 5.38% GT-best mTIoU and 1.96% F1@50, versus 0.17% and 0.00% for Qwen inference. TimeLens2 frame accuracy was 11.31%. It returned a span for 128 of the 130 test queries whose action class was absent in the window's annotations.
