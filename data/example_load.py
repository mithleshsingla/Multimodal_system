"""
Minimal example loader for the Cross-Modal Contrastive Alignment dataset.

Run from the directory containing the .jsonl files:
    python example_load.py
"""

import json
from pathlib import Path
import numpy as np


def load_jsonl(path: Path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def main():
    here = Path(__file__).parent

    cues = load_jsonl(here / "cue_library.jsonl")
    train = load_jsonl(here / "train.jsonl")
    val = load_jsonl(here / "val.jsonl")
    test = load_jsonl(here / "test.jsonl")

    print(f"Cues:    {len(cues)} (gallery size for retrieval)")
    print(f"Train:   {len(train)} records")
    print(f"Val:     {len(val)} records")
    print(f"Test:    {len(test)} records")
    print()

    # First few cues
    print("First five cues:")
    for c in cues[:5]:
        print(f"  {c['cue_id']}: {c['text']!r}")
    print()

    # Inspect one record
    r = train[0]
    pose = np.array(r["pose_sequence"], dtype=np.float32)
    print(f"Sample record: id={r['id']}, cue_id={r['cue_id']}, exercise={r['exercise']}")
    print(f"  pose_sequence shape: {pose.shape}  (expected: (30, 17, 3))")
    print(f"  pose value range:    x in [{pose[..., 0].min():.2f}, {pose[..., 0].max():.2f}], "
          f"y in [{pose[..., 1].min():.2f}, {pose[..., 1].max():.2f}], "
          f"z in [{pose[..., 2].min():.2f}, {pose[..., 2].max():.2f}]")
    print()

    # Cue distribution sanity check
    from collections import Counter
    train_counts = Counter(r["cue_id"] for r in train)
    print(f"Train cue distribution: min={min(train_counts.values())}, "
          f"max={max(train_counts.values())}, mean={sum(train_counts.values())/len(train_counts):.1f}")


if __name__ == "__main__":
    main()
