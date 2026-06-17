# Data specification

## Schema

Every record in `train.jsonl`, `val.jsonl`, and `test.jsonl` is a single JSON
object on its own line, with the following fields:

```jsonc
{
  "id":            "train_00001",          // unique identifier for the record
  "pose_sequence": [[[x, y, z], ...], ...],// list of 30 frames, each 17 keypoints, each (x, y, z)
  "cue_id":        "cue_03",               // foreign key into cue_library.jsonl
  "exercise":      "squat"                 // optional metadata; do NOT feed this to your model
}
```

`pose_sequence` is a 3D nested list of shape `(30, 17, 3)`. If you load it as a
NumPy array, you should get exactly that shape.

`cue_library.jsonl` has one entry per cue:

```jsonc
{
  "cue_id": "cue_00",
  "text":   "drop your hips lower"
}
```

There are exactly 50 cues in total. They are the retrieval gallery for evaluation.

## Coordinate system

All coordinates are in metres in a body-centred world frame:

| Axis | Direction         |
| ---- | ----------------- |
|  X   | Left (positive) / right (negative) |
|  Y   | Up (positive)     |
|  Z   | Forward (positive away from viewer) |

The origin is approximately at the user's hips at rest. Different records will
have small per-record translation offsets (camera framing) and small rotations
in the X–Z plane (camera angle), which is part of the realism. Normalising for
these is one of the design choices we want to see you make.

## Keypoint order

The 17 keypoints follow the standard COCO ordering:

| Index | Keypoint        |
| ----- | --------------- |
|  0    | nose            |
|  1    | left eye        |
|  2    | right eye       |
|  3    | left ear        |
|  4    | right ear       |
|  5    | left shoulder   |
|  6    | right shoulder  |
|  7    | left elbow      |
|  8    | right elbow     |
|  9    | left wrist      |
|  10   | right wrist     |
|  11   | left hip        |
|  12   | right hip       |
|  13   | left knee       |
|  14   | right knee      |
|  15   | left ankle      |
|  16   | right ankle     |

## What is in the data, what is not

- **In:** body proportion variation (~5%), per-record translation jitter,
  small rotation jitter, per-keypoint Gaussian sensor noise, occasional small
  temporal shifts.
- **Not in:** missing keypoints, occlusion masks, confidence scores. Every
  keypoint in every frame is present and valid. (Real data will have occlusion;
  this synthetic set deliberately removes it so you can focus on the alignment
  problem.)

## Normalisation choices we expect you to consider

We will not penalise you for choosing to skip normalisation, but we will read
your README carefully on this. Some options worth thinking about:

- Centre by the hip mid-point per frame so absolute camera position does not
  appear in the input.
- Scale by torso length (shoulder–hip distance) so body size variation is
  removed.
- Rotate around the vertical (Y) axis so the user faces a canonical direction.
- Subtract the first frame's pose to convert to "motion deltas".

You do not have to do any or all of these. State your choice in your README.


## A note on data leakage

Records are independent samples around per-cue prototypes. There is no
identifier overlap between splits. However, two records with the same `cue_id`
in different splits will share underlying motion structure by design — that is
the whole point of the contrastive task. This is not leakage; it is the signal
you are training on.
