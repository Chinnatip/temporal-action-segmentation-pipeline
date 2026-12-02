# Run the MultiSports football pilot

1. Install CUDA PyTorch and matching torchvision first. Install `requirements-tas.txt` into the same environment as the Jupyter kernel. Check that `torch.cuda.is_available()` is true. Install FFmpeg with libx264 and put it on PATH.
2. Open [MultiSports on Hugging Face](https://huggingface.co/datasets/MCG-NJU/SportsAction), accept the dataset conditions with your own account, then authenticate locally with a read token using `hf auth login`. Keep the token out of both Git and notebook cells. If you already have the pinned release files, place `football.tar` and `multisports_GT.pkl` in `tas_runs/multisports/source/`.
3. Open `qwen_asrf_vs_timelens2.ipynb` from the repository root. Run all cells. The first data cell downloads the labeled football archive (about 12.3 GB) and annotations, builds MP4 windows, and writes a manifest and dataset summary. The same source video is never assigned to both splits. The unlabeled competition test release is outside this pilot.
4. Inference samples video at 2 FPS with a 480 × 480 per-frame pixel budget and scores at 10 Hz. Qwen uses one query per window. TimeLens2 uses one query for each foreground class and can take substantially longer. The notebook trains the Qwen refiner for five epochs. TimeLens2 uses inference only.
5. The notebook writes each raw reply before parsing. Re-running with the same run directory reuses valid replies and complete prediction files. Change the run directory for a different manifest, model revision, sampling configuration, or inference code. Review each model's `parse_failures.json`. An unparseable reply asserts no foreground span and is recorded separately.
6. After inference and evaluation finish, generate the figures:

   ```bash
   python -m scripts.plot_multisports tas_runs/multisports
   ```

   Open `iou-by-clip.png` for the baseline comparison and `timeline-test-*.png` for per-clip labels. Hatching indicates disagreement with the annotated timeline. `metrics.json` holds aggregate scores, `per_clip.csv` holds clip-level scores, and `*_confusion.csv` gives ground-truth rows and predicted columns.

For the completed pilot, expect 60 raw Qwen replies and 900 raw TimeLens2 replies. The last report writes three scored methods (Qwen, Qwen + refiner, and TimeLens2), one confusion CSV per method, and per-clip rows for all 11 held-out windows.
