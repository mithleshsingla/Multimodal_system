"""
eval.py — Task 3: Evaluation on the cue library (test set).

Reproduces all reported numbers from a saved checkpoint in a single command:
    python eval.py --checkpoint outputs/run_default/best_model.pt

Metrics:
    Recall@1, Recall@5, Recall@10 for pose→cue retrieval.
    Gallery: ALL 50 cues (not in-batch texts — this is the key distinction).

Baselines:
    1. Random permutation baseline.
    2. Non-learned baseline: mean-pool pose frames + frozen text encoder,
       no contrastive training.

The trained model is expected to clearly outperform both.
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from model import DualEncoder, TextEncoder, normalise_pose, count_parameters
from train import PoseCueDataset, compute_recall_at_k


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Baseline 1: Random permutation
# ---------------------------------------------------------------------------

def random_baseline(
    cue_ids: list[str],
    gallery_cue_ids: list[str],
    ks: tuple[int, ...] = (1, 5, 10),
    n_trials: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """
    Simulate retrieval by uniformly sampling a random permutation of the
    gallery for each query, averaged over n_trials for a stable estimate.
    Analytically: R@k = k / |gallery| = k / 50.
    We compute it empirically for transparency and to confirm the formula.
    """
    rng = random.Random(seed)
    G = len(gallery_cue_ids)
    cue_to_idx = {cid: i for i, cid in enumerate(gallery_cue_ids)}
    gt_indices = [cue_to_idx[cid] for cid in cue_ids]
    N = len(cue_ids)

    results = {f"R@{k}": 0.0 for k in ks}
    for _ in range(n_trials):
        for i, gt_idx in enumerate(gt_indices):
            perm = list(range(G))
            rng.shuffle(perm)
            for k in ks:
                if gt_idx in perm[:k]:
                    results[f"R@{k}"] += 1.0

    for k in ks:
        results[f"R@{k}"] /= (N * n_trials)

    return results


# ---------------------------------------------------------------------------
# Baseline 2: Non-learned (mean-pool pose + frozen text encoder)
# ---------------------------------------------------------------------------

@torch.no_grad()
def nonlearned_baseline(
    test_loader: DataLoader,
    cue_library: list[dict],
    tokenizer,
    device: torch.device,
    cfg: dict,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """
    Non-learned baseline:
      - Pose representation: mean over all 30 frames, all 17 joints → 51-d vector,
        then L2-normalise. No training, no projection.
      - Text representation: frozen all-MiniLM-L6-v2, mean-pool token embeddings,
        L2-normalise. Same backbone as our trained model but with no LoRA, no
        projection head, no contrastive training.
      - Retrieval: cosine similarity between 51-d pose and 384-d text is undefined,
        so we project pose to 384 via a random (untrained) linear layer, then
        L2-normalise. The random projection is fixed with seed 0.

    This baseline uses the same text encoder infrastructure but zero training signal,
    so it tests whether the task is trivially solved by the text encoder alone.
    """
    # -- Frozen text encoder (no LoRA, no projection head) --
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(cfg["text_model_name"]).to(device)
    for p in st.parameters():
        p.requires_grad_(False)
    st.eval()

    # -- Fixed random linear projection: 51 → 384 (seed=0 for reproducibility) --
    torch.manual_seed(0)
    rand_proj = torch.randn(51, 384, device=device)
    rand_proj = F.normalize(rand_proj, dim=0)  # column-normalise

    max_text_len = cfg.get("max_text_len", 64)

    # -- Encode gallery texts --
    gallery_cue_ids = [c["cue_id"] for c in cue_library]
    gallery_embs = []
    for c in cue_library:
        enc = tokenizer(
            c["text"],
            max_length=max_text_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        out = st[0].auto_model(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
        )
        mask = enc["attention_mask"].to(device).unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        gallery_embs.append(F.normalize(pooled, dim=-1))
    gallery_embs = torch.cat(gallery_embs, dim=0)  # (50, 384)

    # -- Encode test poses --
    all_pose_embs = []
    all_cue_ids = []

    for batch in test_loader:
        pose = batch["pose"].to(device)  # (B, 30, 17, 3)
        # Mean-pool over frames and joints → (B, 51)
        B = pose.size(0)
        flat = pose.reshape(B, 30, 51).mean(dim=1)  # (B, 51)
        # Random linear projection → (B, 384)
        proj = flat @ rand_proj
        pose_emb = F.normalize(proj, dim=-1)   # (B, 384)

        all_pose_embs.append(pose_emb.cpu())
        all_cue_ids.extend(batch["cue_id"])

    all_pose_embs = torch.cat(all_pose_embs, dim=0)  # (N_test, 384)

    recall = compute_recall_at_k(
        all_pose_embs,
        gallery_embs.cpu(),
        all_cue_ids,
        gallery_cue_ids,
        ks=ks,
    )
    return recall


# ---------------------------------------------------------------------------
# Trained model evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_trained_model(
    model: DualEncoder,
    test_loader: DataLoader,
    cue_library: list[dict],
    tokenizer,
    device: torch.device,
    cfg: dict,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """
    Encode all 50 gallery cues and all test poses, then compute Recall@K.
    Gallery is the FULL 50-cue library — not in-batch texts.
    """
    model.eval()
    max_text_len = cfg.get("max_text_len", 64)

    gallery_cue_ids = [c["cue_id"] for c in cue_library]

    # -- Encode full 50-cue gallery --
    gallery_embs = []
    for c in cue_library:
        enc = tokenizer(
            c["text"],
            max_length=max_text_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        emb = model.encode_text(
            enc["input_ids"].to(device),
            enc["attention_mask"].to(device),
        )
        gallery_embs.append(emb.cpu())
    gallery_embs = torch.cat(gallery_embs, dim=0)  # (50, D)

    # -- Encode test poses --
    all_pose_embs = []
    all_cue_ids = []

    for batch in test_loader:
        pose = batch["pose"].to(device)
        pose_emb = model.encode_pose(pose)
        all_pose_embs.append(pose_emb.cpu())
        all_cue_ids.extend(batch["cue_id"])

    all_pose_embs = torch.cat(all_pose_embs, dim=0)  # (N_test, D)

    recall = compute_recall_at_k(
        all_pose_embs,
        gallery_embs,
        all_cue_ids,
        gallery_cue_ids,
        ks=ks,
    )
    return recall


# ---------------------------------------------------------------------------
# Pretty-print table
# ---------------------------------------------------------------------------

def print_results_table(results: dict[str, dict[str, float]]):
    ks = [1, 5, 10]
    header = f"{'Method':<35} {'R@1':>8} {'R@5':>8} {'R@10':>8}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for method, metrics in results.items():
        row = f"{method:<35}"
        for k in ks:
            val = metrics.get(f"R@{k}", float("nan"))
            row += f" {val:>8.4f}"
        print(row)
    print("=" * len(header))
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    set_seed(args.seed)

    # -- Load checkpoint --
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]

    # CLI data_dir overrides checkpoint's cfg (useful for fresh checkouts)
    if args.data_dir:
        cfg["data_dir"] = args.data_dir

    data_dir = Path(cfg["data_dir"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device        : {device}")
    print(f"Checkpoint    : {args.checkpoint}")
    print(f"Val R@1 (ckpt): {ckpt.get('val_recall1', 'N/A')}")
    print(f"Checkpoint epoch: {ckpt.get('epoch', 'N/A')}\n")

    # -- Data --
    tokenizer = AutoTokenizer.from_pretrained(cfg["text_model_name"])
    cue_library = load_jsonl(data_dir / "cue_library.jsonl")

    test_ds = PoseCueDataset(
        data_dir / "test.jsonl",
        data_dir / "cue_library.jsonl",
        tokenizer,
        cfg.get("max_text_len", 64),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,   # single-process for eval — avoids any fork issues
        pin_memory=False,
    )
    print(f"Test set size : {len(test_ds)} records")
    print(f"Gallery size  : {len(cue_library)} cues\n")

    all_results = {}

    # -- Baseline 1: Random --
    print("Running baseline 1: random permutation ...")
    all_cue_ids = [r["cue_id"] for r in load_jsonl(data_dir / "test.jsonl")]
    gallery_cue_ids = [c["cue_id"] for c in cue_library]
    random_results = random_baseline(all_cue_ids, gallery_cue_ids, seed=args.seed)
    all_results["Random (analytical ≈ k/50)"] = random_results
    print(f"  R@1={random_results['R@1']:.4f}  R@5={random_results['R@5']:.4f}  R@10={random_results['R@10']:.4f}")

    # -- Baseline 2: Non-learned --
    print("Running baseline 2: non-learned (mean-pool + frozen text encoder) ...")
    nonlearned_results = nonlearned_baseline(
        test_loader, cue_library, tokenizer, device, cfg
    )
    all_results["Non-learned (mean-pool + frozen text)"] = nonlearned_results
    print(f"  R@1={nonlearned_results['R@1']:.4f}  R@5={nonlearned_results['R@5']:.4f}  R@10={nonlearned_results['R@10']:.4f}")

    # -- Trained model --
    print("Running trained model ...")
    model = DualEncoder(
        embed_dim=cfg["embed_dim"],
        lora_rank=cfg["lora_rank"],
        text_model_name=cfg["text_model_name"],
        fixed_temperature=cfg.get("fixed_temperature", None),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    counts = count_parameters(model)
    print(f"  Model params  — total: {counts['total']:,}  trainable: {counts['trainable']:,}")

    trained_results = evaluate_trained_model(
        model, test_loader, cue_library, tokenizer, device, cfg
    )
    all_results[f"Trained dual-encoder (ours)"] = trained_results
    print(f"  R@1={trained_results['R@1']:.4f}  R@5={trained_results['R@5']:.4f}  R@10={trained_results['R@10']:.4f}")

    # -- Summary table --
    print_results_table(all_results)

    # -- Save to JSON --
    out_dir = Path(args.checkpoint).parent
    out_path = out_dir / "test_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Results saved to {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate dual-encoder on test set")
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to best_model.pt saved by train.py",
    )
    parser.add_argument(
        "--data_dir", type=str, default=None,
        help="Override data directory from checkpoint config (useful for fresh checkouts)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=64,
        help="Batch size for encoding (doesn't affect metrics)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    main(args)