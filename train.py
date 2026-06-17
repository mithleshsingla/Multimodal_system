"""
train.py — Symmetric InfoNCE training loop for cross-modal contrastive alignment.

Usage:
    python train.py --config configs/default.yaml

Key design decisions:
    - Loss: symmetric InfoNCE (pose→text + text→pose, averaged), implemented
      from scratch. Embeddings are already L2-normalised by the encoders, so
      logits are cosine similarities scaled by learned temperature.
    - Optimizer: AdamW with weight decay on non-bias/norm params only.
    - LR schedule: linear warmup + cosine decay (standard for contrastive training).
    - Checkpointing: saves best model by validation Recall@1 (retrieval metric
      that directly reflects the deployment objective).
    - Logging: train loss, val loss, val Recall@{1,5,10} every epoch.
    - Seeds: fully reproducible via --seed argument.
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

# Avoid tokenizer deadlock warnings when DataLoader forks worker processes.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

import yaml

from model import DualEncoder, count_parameters


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PoseCueDataset(Dataset):
    """
    Loads pose sequences and maps cue_id → cue text.
    Returns pose tensor + tokenised cue text per record.
    """

    def __init__(self, jsonl_path: str, cue_library_path: str, tokenizer, max_text_len: int = 64):
        self.records = self._load_jsonl(jsonl_path)
        cue_list = self._load_jsonl(cue_library_path)
        self.cue_map = {c["cue_id"]: c["text"] for c in cue_list}
        self.tokenizer = tokenizer
        self.max_text_len = max_text_len

    @staticmethod
    def _load_jsonl(path: str):
        with open(path) as f:
            return [json.loads(line) for line in f]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        pose = torch.tensor(rec["pose_sequence"], dtype=torch.float32)  # (30, 17, 3)
        cue_text = self.cue_map[rec["cue_id"]]
        enc = self.tokenizer(
            cue_text,
            max_length=self.max_text_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "pose": pose,
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "cue_id": rec["cue_id"],
        }


# ---------------------------------------------------------------------------
# Symmetric InfoNCE Loss (implemented from scratch)
# ---------------------------------------------------------------------------

def symmetric_infonce_loss(
    pose_emb: torch.Tensor,
    text_emb: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """
    Symmetric InfoNCE loss in the CLIP style.

    Both pose_emb and text_emb are already L2-normalised (done in the encoders).
    The ground-truth for a batch of B pairs is the identity matrix: pair i
    matches only text i (and vice versa). All off-diagonal entries are negatives.

    Loss = 0.5 * (CE over rows + CE over columns)

    Args:
        pose_emb:    (B, D)  L2-normalised
        text_emb:    (B, D)  L2-normalised
        temperature: scalar  (learnable, clamped positive)

    Returns:
        loss: scalar
    """
    B = pose_emb.size(0)

    # Cosine similarity matrix (B, B); already unit-normed so dot product = cosine sim
    logits = torch.matmul(pose_emb, text_emb.t()) / temperature  # (B, B)

    # Ground-truth: diagonal is the positive pair
    labels = torch.arange(B, device=pose_emb.device)

    # pose → text: each row is a distribution over text candidates
    loss_p2t = F.cross_entropy(logits, labels)

    # text → pose: each column is a distribution over pose candidates (transpose)
    loss_t2p = F.cross_entropy(logits.t(), labels)

    return (loss_p2t + loss_t2p) / 2.0


# ---------------------------------------------------------------------------
# Retrieval metric (Recall@K) — used on val set each epoch
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_recall_at_k(
    pose_embs: torch.Tensor,
    text_embs: torch.Tensor,
    cue_ids: list[str],
    gallery_cue_ids: list[str],
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """
    Pose → cue retrieval Recall@K against the FULL gallery (all 50 cues),
    not just in-batch texts.

    Args:
        pose_embs:       (N, D)   L2-normalised pose embeddings
        text_embs:       (G, D)   L2-normalised gallery embeddings (G=50)
        cue_ids:         length-N  ground-truth cue_id per query
        gallery_cue_ids: length-G  cue_id for each gallery position
        ks: tuple of K values

    Returns:
        dict like {"R@1": 0.72, "R@5": 0.91, "R@10": 0.96}
    """
    # Build ground-truth index tensor — fully vectorised, no Python loop
    cue_to_idx = {cid: i for i, cid in enumerate(gallery_cue_ids)}
    gt_indices = torch.tensor(
        [cue_to_idx[cid] for cid in cue_ids], dtype=torch.long
    )  # (N,)

    # Similarity matrix (N, G)
    sims = torch.matmul(pose_embs, text_embs.t())

    results = {}
    max_k = max(ks)
    topk_indices = sims.topk(max_k, dim=1).indices  # (N, max_k)

    for k in ks:
        # Check if gt index appears in top-k for each query
        hits = (topk_indices[:, :k] == gt_indices.unsqueeze(1)).any(dim=1).float()
        results[f"R@{k}"] = hits.mean().item()

    return results


# ---------------------------------------------------------------------------
# Learning rate schedule: linear warmup + cosine decay
# ---------------------------------------------------------------------------

def get_lr_lambda(warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_lambda


# ---------------------------------------------------------------------------
# Training epoch
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: DualEncoder,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epoch: int,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = len(loader)

    for batch_idx, batch in enumerate(loader):
        pose = batch["pose"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        optimizer.zero_grad()

        pose_emb, text_emb, temperature = model(pose, input_ids, attention_mask)
        loss = symmetric_infonce_loss(pose_emb, text_emb, temperature)

        loss.backward()

        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

        if (batch_idx + 1) % max(1, n_batches // 5) == 0:
            lr = scheduler.get_last_lr()[0]
            print(f"  Epoch {epoch} [{batch_idx+1}/{n_batches}]  "
                  f"loss={loss.item():.4f}  temp={temperature.item():.4f}  lr={lr:.2e}")

    return total_loss / n_batches


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def validate(
    model: DualEncoder,
    val_loader: DataLoader,
    gallery_cue_ids: list[str],
    device: torch.device,
    tokenizer,
    cue_texts: list[str],
    max_text_len: int = 64,
) -> tuple[float, dict[str, float]]:
    """
    Returns (val_loss, recall_dict).
    Recall is computed against the FULL 50-cue gallery.
    """
    model.eval()

    # --- 1. Encode the full gallery (50 cues) ---
    gallery_embs = []
    for text in cue_texts:
        enc = tokenizer(
            text,
            max_length=max_text_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        emb = model.encode_text(
            enc["input_ids"].to(device),
            enc["attention_mask"].to(device),
        )
        gallery_embs.append(emb)
    gallery_embs = torch.cat(gallery_embs, dim=0)  # (50, D)

    # --- 2. Encode all val poses; collect val loss ---
    all_pose_embs = []
    all_text_embs = []
    all_cue_ids = []
    total_loss = 0.0
    n_batches = 0

    for batch in val_loader:
        pose = batch["pose"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        pose_emb, text_emb, temperature = model(pose, input_ids, attention_mask)
        loss = symmetric_infonce_loss(pose_emb, text_emb, temperature)

        total_loss += loss.item()
        n_batches += 1

        all_pose_embs.append(pose_emb.cpu())
        all_text_embs.append(text_emb.cpu())
        all_cue_ids.extend(batch["cue_id"])

    all_pose_embs = torch.cat(all_pose_embs, dim=0)   # (N_val, D)
    val_loss = total_loss / max(1, n_batches)

    # --- 3. Recall against full gallery ---
    recall = compute_recall_at_k(
        all_pose_embs,
        gallery_embs.cpu(),
        all_cue_ids,
        gallery_cue_ids,
    )

    return val_loss, recall


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main(cfg: dict):
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_dir = Path(cfg["data_dir"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(cfg["text_model_name"])

    # --- Cue library ---
    with open(data_dir / "cue_library.jsonl") as f:
        cue_library = [json.loads(line) for line in f]
    gallery_cue_ids = [c["cue_id"] for c in cue_library]
    cue_texts = [c["text"] for c in cue_library]

    # --- Datasets & loaders ---
    train_ds = PoseCueDataset(
        data_dir / "train.jsonl", data_dir / "cue_library.jsonl",
        tokenizer, cfg["max_text_len"]
    )
    val_ds = PoseCueDataset(
        data_dir / "val.jsonl", data_dir / "cue_library.jsonl",
        tokenizer, cfg["max_text_len"]
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"], shuffle=True,
        num_workers=cfg.get("num_workers", 2), pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["batch_size"], shuffle=False,
        num_workers=cfg.get("num_workers", 2), pin_memory=True,
    )

    # --- Model ---
    model = DualEncoder(
        embed_dim=cfg["embed_dim"],
        lora_rank=cfg["lora_rank"],
        text_model_name=cfg["text_model_name"],
        fixed_temperature=cfg.get("fixed_temperature", None),  # None → learnable
    ).to(device)

    pose_counts = count_parameters(model.pose_encoder)
    text_counts = count_parameters(model.text_encoder)
    total_counts = count_parameters(model)
    print(f"\nPose encoder   — total: {pose_counts['total']:>10,}  trainable: {pose_counts['trainable']:>10,}")
    print(f"Text encoder   — total: {text_counts['total']:>10,}  trainable: {text_counts['trainable']:>10,}")
    print(f"Full model     — total: {total_counts['total']:>10,}  trainable: {total_counts['trainable']:>10,}")
    assert pose_counts["trainable"] <= 10_000_000, "Pose encoder exceeds 10M param budget!"

    # --- Optimizer: weight decay only on non-bias / non-LayerNorm params ---
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bias" in name or "norm" in name.lower() or "embedding" in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg["weight_decay"]},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg["lr"],
        betas=(0.9, 0.98),
        eps=1e-6,
    )

    # --- LR schedule ---
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg["epochs"]
    warmup_steps = int(cfg.get("warmup_ratio", 0.05) * total_steps)

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, get_lr_lambda(warmup_steps, total_steps)
    )

    # --- Training loop ---
    best_recall1 = -1.0
    log_rows = []

    print(f"\nStarting training for {cfg['epochs']} epochs "
          f"({steps_per_epoch} steps/epoch, {warmup_steps} warmup steps)\n")

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device, epoch)

        val_loss, recall = validate(
            model, val_loader, gallery_cue_ids,
            device, tokenizer, cue_texts, cfg["max_text_len"]
        )

        elapsed = time.time() - t0
        r1 = recall["R@1"]
        r5 = recall["R@5"]
        r10 = recall["R@10"]

        print(
            f"Epoch {epoch:>3}/{cfg['epochs']}  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"R@1={r1:.4f}  R@5={r5:.4f}  R@10={r10:.4f}  "
            f"temp={model.temperature.item():.4f}  "
            f"time={elapsed:.1f}s"
        )

        log_rows.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "R@1": round(r1, 6),
            "R@5": round(r5, 6),
            "R@10": round(r10, 6),
            "temperature": round(model.temperature.item(), 6),
        })

        # Save best checkpoint (by val Recall@1)
        if r1 > best_recall1:
            best_recall1 = r1
            ckpt_path = out_dir / "best_model.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_recall1": r1,
                    "val_loss": val_loss,
                    "cfg": cfg,
                },
                ckpt_path,
            )
            print(f"  ✓ Saved best checkpoint (R@1={r1:.4f}) → {ckpt_path}")

    # Save training log
    log_path = out_dir / "training_log.json"
    with open(log_path, "w") as f:
        json.dump(log_rows, f, indent=2)
    print(f"\nTraining complete. Best val R@1 = {best_recall1:.4f}")
    print(f"Log saved to {log_path}")
    print(f"Checkpoint saved to {out_dir / 'best_model.pt'}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train dual-encoder contrastive model")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                        help="Path to YAML config file")
    # Allow CLI overrides of any config key
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lora_rank", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # CLI overrides
    for key in ["data_dir", "output_dir", "epochs", "batch_size", "lr", "lora_rank", "seed"]:
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val

    print("Config:")
    for k, v in cfg.items():
        print(f"  {k}: {v}")
    print()

    main(cfg)