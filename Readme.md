# Cross-Modal Contrastive Alignment
### Take-Home Assignment — Nutpaa Technologies | AI/ML Engineer (Multimodal Systems)

A dual-encoder contrastive model that aligns 1-second pose sequences (30 × 17 × 3 COCO keypoints) with short coaching-cue strings in a shared L2-normalised embedding space. At inference, a test pose retrieves its correct coaching cue by nearest-neighbour search over a 50-cue gallery.

---

## Quick start

```bash
# 1. Install dependencies
pip install torch torchvision torchaudio
pip install transformers sentence-transformers peft pyyaml numpy

# 2. Place the .jsonl files in data/
#    data/train.jsonl  data/val.jsonl  data/test.jsonl  data/cue_library.jsonl

# 3. Train (best checkpoint saved to outputs/run_default/best_model.pt)
python train.py --config configs/default.yaml

# 4. Evaluate on test set (reproduces all reported numbers)
python eval.py --checkpoint outputs/ablation_temp_fixed/best_model.pt
```

> **Reproducibility:** all experiments use `seed=42`. A fresh checkout with the saved checkpoint reproduces the test numbers in a single `eval.py` call — no manual steps.

---

## Repository structure

```
.
├── model.py                  # PoseEncoder, TextEncoder (LoRA), DualEncoder
├── train.py                  # symmetric InfoNCE training loop
├── eval.py                   # test-set evaluation + two baselines
├── configs/
│   ├── default.yaml          # learnable temperature, LoRA rank=8
│   ├── ablation_temp_fixed.yaml   # fixed temperature=0.07
│   └── ablation_lora_rank4.yaml   # LoRA rank=4
├── data/                     # place .jsonl files here
├── outputs/                  # checkpoints and logs (git-ignored)
├── REFLECTION.md
└── README.md
```

---

## Architecture

**Pose encoder** (`model.py :: PoseEncoder`) is a small temporal transformer. Each of the 30 frames has its 17 keypoints flattened to a 51-d vector, linearly projected to `d_model=256`, and summed with a learnable positional embedding. Three pre-norm `TransformerEncoderLayer` blocks (4 heads, FFN=512, dropout=0.1) process the sequence. The output is mean-pooled over time, passed through a 2-layer GELU projection head, and L2-normalised to a 256-d embedding. Total trainable parameters: **~1.2M** (well under the 10M ceiling). Transformer was chosen over GRU or 1D-conv because self-attention lets every frame attend to every other frame directly, capturing both local joint geometry and long-range motion shape without sequential bottlenecks.

**Text encoder** (`model.py :: TextEncoder`) wraps `sentence-transformers/all-MiniLM-L6-v2`. The backbone is frozen; LoRA (rank=8, alpha=16) is applied to the Q and V projections of every attention layer, adding ~180K trainable parameters versus 22M for full fine-tuning. A 2-layer GELU projection head maps the 384-d backbone output to the same 256-d shared space.

**Temperature** is a fixed scalar (τ=0.07) in the best run. See ablation section for why learnable temperature underperformed.

---

## Pose normalisation

Applied in `model.py :: normalise_pose` before the encoder sees any data:

1. **Hip-midpoint centering per frame** — subtracts the mean of keypoints 11 (left hip) and 12 (right hip) from all keypoints in that frame, removing per-record camera-translation jitter.
2. **Torso-length scaling** — divides by the mean left-shoulder-to-left-hip distance across all 30 frames, removing body-size variation.
3. **No Y-axis rotation correction** — the rotation noise in the dataset is small (a few degrees). An algebraic fix introduces discontinuities near ±180° and is more fragile than learning rotational invariance from data. Omitting it is a deliberate choice, not an oversight.

---

## LoRA details

| Property | Value |
|---|---|
| Applied to | Text encoder (all-MiniLM-L6-v2) Q and V projections |
| Rank (r) | 8 (default) / 4 (ablation) |
| Alpha | 2 × rank |
| Dropout | 0.05 |
| Trainable delta | ~180K params (rank=8) / ~90K params (rank=4) |
| Full fine-tune equivalent | ~22M params |
| Compression ratio | ~122× |

LoRA is placed on the **text encoder** because the backbone arrives with strong pre-trained language priors that need domain adaptation toward motion-grounded cues. The pose encoder trains from scratch and has no prior to adapt.

---

## Training details

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW (β₁=0.9, β₂=0.98, ε=1e-6) |
| Learning rate | 3e-4 with linear warmup (5%) + cosine decay |
| Weight decay | 0.01 (non-bias/norm params only) |
| Batch size | 64 |
| Epochs | 30 |
| Grad clip | max norm 1.0 |
| Seed | 42 |

Loss function (implemented from scratch, no library helper):

```python
logits = pose_emb @ text_emb.T / temperature   # (B, B) cosine similarity
labels = torch.arange(B)                        # diagonal = positive pairs
loss = 0.5 * (cross_entropy(logits, labels) + cross_entropy(logits.T, labels))
```

Checkpointing: best model saved by validation Recall@1 against the full 50-cue gallery (not in-batch texts).

---

## Final results — test set

Gallery: all 50 cues. Evaluation: pose→cue retrieval Recall@K.

| Method | R@1 | R@5 | R@10 |
|---|---|---|---|
| Random permutation | 0.0197 | 0.0990 | 0.1991 |
| Non-learned (mean-pool + frozen text) | 0.0200 | 0.1000 | 0.2160 |
| **Trained dual-encoder (fixed τ=0.07)** | **0.9200** | **1.0000** | **1.0000** |

The trained model outperforms both baselines by a large margin. The non-learned baseline barely exceeds random, confirming the pose encoder carries the retrieval signal.

Reproduce with:
```bash
python eval.py --checkpoint outputs/ablation_temp_fixed/best_model.pt
```

---

## Ablation results

Two ablations, one variable changed at a time, all other hyperparameters identical to the default config (seed=42, 30 epochs, batch=64, rank=8).

| Ablation | What changed | Val R@1 | Test R@1 | Test R@5 | Test R@10 |
|---|---|---|---|---|---|
| Default (learnable τ) | — | 0.508 | 0.528 | 0.900 | 1.000 |
| **Fixed τ=0.07** | Temperature frozen | **0.932** | **0.920** | **1.000** | **1.000** |
| LoRA rank=4 | rank 8→4 | 0.528 | 0.508 | 0.864 | 0.976 |

**Temperature (ablation 1):** fixing τ=0.07 produced a dramatically better model (+40pp R@1 on test vs learnable temperature). The learnable temperature drifted to τ=12.27 by epoch 30, making the similarity distribution pathologically sharp for a 50-class gallery with 2K training examples. At that temperature, the model assigns near-zero probability to all but the single nearest gallery text, meaning any small geometry error becomes a hard miss rather than a soft penalisation — gradient signal collapses. Fixed τ=0.07 (the CLIP default) keeps the distribution appropriately soft throughout training.

**LoRA rank (ablation 2):** rank=4 slightly underperforms rank=8 on test R@1 (0.508 vs 0.528) but both collapse at R@10 (0.976 vs 1.000). The difference is small, suggesting the 50-cue vocabulary is not rich enough to reward extra LoRA capacity. On a larger or more semantically diverse cue library, rank=8 would likely pull further ahead.

---

## Assumptions

- The `exercise` field in training records is **not** fed to either encoder (per spec).
- All 50 cues appear in all splits; retrieval is not zero-shot.
- Confidence scores and occlusion masks are absent (synthetic data); real deployment would need robustness to missing keypoints.
- `sentence-transformers/all-MiniLM-L6-v2` is downloaded from HuggingFace Hub on first run. No other external model downloads are required.

---

## Known limitations

- The learnable-temperature training run is sensitive to initialisation and converges to a degenerate high-temperature regime on this dataset size. Fixed τ is a pragmatic workaround, not a principled solution.
- The 50-cue gallery is small enough that R@5 and R@10 saturate quickly; discriminating among semantically similar cues (e.g. "drop your hips lower" vs "sit deeper into the squat") would stress-test the model more meaningfully.
- No hard-negative mining is implemented. With a 64-item batch and 50 cues, in-batch negatives are unlikely to include semantically confusable cues, which limits the difficulty of the contrastive signal in later epochs.

---

## Tech stack

| Component | Library / tool |
|---|---|
| Deep learning | PyTorch |
| Transformer backbone | HuggingFace `transformers` |
| Sentence embeddings | `sentence-transformers` |
| LoRA | `peft` (HuggingFace) |
| Config | PyYAML |
| Numerics | NumPy |
| IDE | VS Code |
| Python | 3.11+ |

---

## Known good run command (fully reproducible)

```bash
# Train best model
python train.py --config configs/ablation_temp_fixed.yaml

# Evaluate
python eval.py --checkpoint outputs/ablation_temp_fixed/best_model.pt
```

Expected output:
```
Method                                   R@1      R@5     R@10
Trained dual-encoder (ours)           0.9200   1.0000   1.0000
```