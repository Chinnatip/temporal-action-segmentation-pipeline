# Why this experiment uses MultiSports

The project began as a football video demo where Qwen proposed event timestamps and SAM 3 tracked objects. That source provided clip-level labels. The current experiment uses human-annotated [MultiSports](https://github.com/MCG-NJU/MultiSports) action tubes, whose frame indices give temporal boundaries.

The two paths ask different questions. Qwen3.5-4B generates a fixed-label timeline for the whole clip. TimeLens2-4B grounds a separate query for each foreground label, then the evaluator merges its outputs into a timeline. The comparison includes differences in checkpoints, prompting, and number of queries.

MultiSports permits simultaneous player actions. To keep the existing single-label evaluation well-defined, the pilot excludes windows with simultaneous distinct labels. This retains 60 of 551 candidate windows under the pinned settings. Generalization to crowded or overlapping actions requires a different experiment.

Frame accuracy includes background. Edit and segmental F1 exclude it. GT-best mTIoU averages the best same-class overlap for each ground-truth action and gives misses zero. Segmental F1 helps distinguish missed actions from extra predictions.

The Qwen refiner is a small ASRF-inspired temporal CNN trained on frozen Qwen label tracks. In the first MultiSports run it collapsed to all background on the held-out set. That produced 72.62% frame accuracy and 0 at F1@50. We retain this result to make the majority-class effect visible. The current handoff compares Qwen and TimeLens2 inference directly and skips TimeLens2 refiner training.

TimeLens2's completed inference run also exposed a class-presence problem. It returned spans for 128 of 130 held-out queries whose queried class was absent from the annotations. Its better temporal overlap on some true actions coexisted with substantial overprediction on background. For that reason, read GT-best mTIoU alongside segmental F1 and the raw query outputs.
