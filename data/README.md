# Cross-Modal Contrastive Alignment — Dataset

This bundle contains the synthetic dataset for the take-home assignment. It is
small, self-contained, and runs on a laptop. No external downloads required.

## Files in this bundle

| File                  | Description                                                     |
| --------------------- | --------------------------------------------------------------- |
| `train.jsonl`         | 2,000 training records: pose sequence + cue id                  |
| `val.jsonl`           | 250 validation records (use for model selection)                |
| `test.jsonl`          | 250 test records (use only for the final reported numbers)      |
| `cue_library.jsonl`   | 50 unique coaching cues — the retrieval gallery                 |
| `data_spec.md`        | Full schema, coordinate system, keypoint order, normalisation   |
| `example_load.py`     | A 30-line loader you can copy-paste                             |
| `README.md`           | This file                                                       |

## 30-second start

```bash
python example_load.py
```

Should print summary statistics and confirm the shapes you expect:
`pose_sequence` is a list of shape `(30, 17, 3)` per record.

## A few notes before you build

- All cues in `cue_library.jsonl` are short coaching phrases a human trainer would
  actually say, e.g. *"drop your hips lower"* or *"keep your chest up"*. There are
  exactly 50 of them. Your retrieval gallery at evaluation time is this full set
  of 50 — not the in-batch texts during training.
- Each record has an optional `exercise` field that names the broad movement
  family (squat, deadlift, push-up, etc.). You may use this for sanity-checking
  or qualitative analysis. It is **not** part of the training signal — your
  encoders should only see the pose sequence and the cue text.
- Splits are disjoint at the record level. Cues are shared across splits (this
  is a retrieval task, not a zero-shot task).
- If you observe Recall@1 substantially above ~50% from a non-learned baseline,
  the data is doing more work than your model. Read `data_spec.md` before you
  conclude this is a model-quality result.

Good luck — we are looking forward to seeing what you build.
