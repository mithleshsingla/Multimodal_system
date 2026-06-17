"""
model.py — Dual-encoder architecture for cross-modal contrastive alignment.

Pose Encoder:
    Small temporal transformer operating over (30, 17, 3) pose sequences.
    Architecture choice: Transformer > GRU/1D-conv because attention allows
    every frame to directly attend to every other frame, capturing both local
    joint correlations and long-range temporal dependencies in ~1s windows.
    GRUs struggle with long-range dependencies; 1D convs miss non-local structure.
    Embedding dimension: 256 — enough capacity for 50-class retrieval without
    overfitting 2 000 training samples; 512 would risk underfitting the text side.

Text Encoder:
    sentence-transformers/all-MiniLM-L6-v2 backbone (frozen) + small trainable
    projection head. LoRA is applied to the text encoder's attention projections
    (Q and V matrices, rank=8) so the text encoder can adapt its representations
    toward the pose-grounded coaching-cue domain without full fine-tuning.
    LoRA placement rationale: the text backbone already understands language well;
    we only need it to shift its output space toward motion-relevant cues.
    Applying LoRA to the pose encoder transformer would be wasteful — it is
    trained from scratch and has far fewer parameters anyway.

Parameter budget:
    Pose encoder: ~1.2M params (well under 10M ceiling).
    Text encoder LoRA delta: ~180K params vs ~22M for full fine-tuning.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from peft import LoraConfig, get_peft_model, TaskType


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def normalise_pose(pose: torch.Tensor) -> torch.Tensor:
    """
    Normalise a batch of pose sequences.

    Strategy (documented choice):
      1. Centre by hip midpoint each frame — removes per-record translation jitter.
      2. Scale by mean torso length (shoulder–hip dist) — removes body-size variation.
      3. No Y-axis rotation — rotation noise is small (~few degrees) and learning
         rotation invariance from data is more robust than a fragile algebraic fix
         that may introduce discontinuities near 180°.

    Args:
        pose: (B, T, J, 3)  float32

    Returns:
        pose: (B, T, J, 3)  normalised
    """
    # COCO indices
    L_HIP, R_HIP = 11, 12
    L_SHOULDER, R_SHOULDER = 5, 6

    # 1. Hip-centre each frame
    hip_mid = (pose[:, :, L_HIP, :] + pose[:, :, R_HIP, :]) / 2.0  # (B, T, 3)
    pose = pose - hip_mid.unsqueeze(2)  # broadcast over J

    # 2. Scale by mean torso length across frames
    l_shoulder = pose[:, :, L_SHOULDER, :]  # (B, T, 3)
    l_hip = pose[:, :, L_HIP, :]
    torso_len = torch.norm(l_shoulder - l_hip, dim=-1).mean(dim=1, keepdim=True)  # (B, 1)
    torso_len = torso_len.unsqueeze(-1).unsqueeze(-1)  # (B, 1, 1, 1)
    torso_len = torso_len.clamp(min=1e-6)
    pose = pose / torso_len

    return pose


# ---------------------------------------------------------------------------
# Pose Encoder
# ---------------------------------------------------------------------------

class PoseTokeniser(nn.Module):
    """
    Project each frame's flattened keypoints (17*3=51 dims) into d_model,
    then add learnable positional embeddings over the T=30 time steps.
    """

    def __init__(self, n_keypoints: int = 17, d_model: int = 256, T: int = 30):
        super().__init__()
        self.proj = nn.Linear(n_keypoints * 3, d_model)
        self.pos_emb = nn.Embedding(T, d_model)
        self.T = T

    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pose: (B, T, J, 3)
        Returns:
            tokens: (B, T, d_model)
        """
        B, T, J, _ = pose.shape
        x = pose.reshape(B, T, J * 3)          # (B, T, 51)
        x = self.proj(x)                        # (B, T, d_model)
        pos = torch.arange(T, device=x.device)
        x = x + self.pos_emb(pos).unsqueeze(0)  # broadcast over B
        return x


class PoseEncoder(nn.Module):
    """
    Temporal transformer pose encoder.

    Architecture:
        - PoseTokeniser: flatten + linear project + positional embedding
        - N transformer encoder layers (pre-LN for training stability)
        - Mean pool over time → projection head → L2-normalised embedding

    Param count (d_model=256, nhead=4, num_layers=3): ~1.2M  ✓ under 10M
    """

    def __init__(
        self,
        n_keypoints: int = 17,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        embed_dim: int = 256,
    ):
        super().__init__()
        self.tokeniser = PoseTokeniser(n_keypoints=n_keypoints, d_model=d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,   # pre-LN: more stable for small datasets
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Projection head: align with shared embedding space
        self.proj_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, embed_dim),
        )

    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pose: (B, T, J, 3)  — already normalised
        Returns:
            emb: (B, embed_dim)  L2-normalised
        """
        tokens = self.tokeniser(pose)           # (B, T, d_model)
        tokens = self.transformer(tokens)       # (B, T, d_model)
        pooled = tokens.mean(dim=1)             # (B, d_model)  mean temporal pool
        emb = self.proj_head(pooled)            # (B, embed_dim)
        return F.normalize(emb, dim=-1)


# ---------------------------------------------------------------------------
# Text Encoder (frozen backbone + LoRA + projection head)
# ---------------------------------------------------------------------------

class TextEncoder(nn.Module):
    """
    sentence-transformers/all-MiniLM-L6-v2 with LoRA on Q and V projections.

    LoRA config:
        rank=8, alpha=16, dropout=0.05
        target_modules: query and value projections in every attention layer
        trainable delta ≈ 180K params  vs  22M for full fine-tuning

    After backbone: a small linear projection head maps 384-d ST output to
    embed_dim (256), keeping the shared space symmetric with the pose encoder.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 embed_dim: int = 256, lora_rank: int = 8):
        super().__init__()

        # Load the backbone; sentence_transformers wraps a HF model
        self.st_model = SentenceTransformer(model_name)
        hf_model = self.st_model[0].auto_model  # underlying HF BertModel

        # Apply LoRA to Q and V projections of all attention layers
        lora_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=lora_rank,
            lora_alpha=lora_rank * 2,
            lora_dropout=0.05,
            target_modules=["query", "value"],
            bias="none",
        )
        self.st_model[0].auto_model = get_peft_model(hf_model, lora_cfg)

        # Freeze everything except LoRA params (peft does this automatically,
        # but be explicit for clarity)
        for name, param in self.st_model.named_parameters():
            if "lora_" not in name:
                param.requires_grad_(False)

        # Projection head: 384 (MiniLM output) → embed_dim
        self.proj_head = nn.Sequential(
            nn.Linear(384, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids:      (B, seq_len)
            attention_mask: (B, seq_len)
        Returns:
            emb: (B, embed_dim)  L2-normalised
        """
        out = self.st_model[0].auto_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # Mean pool over token dimension (same as sentence-transformers default)
        token_embs = out.last_hidden_state          # (B, seq_len, 384)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (token_embs * mask).sum(1) / mask.sum(1).clamp(min=1e-9)  # (B, 384)

        emb = self.proj_head(pooled)                # (B, embed_dim)
        return F.normalize(emb, dim=-1)


# ---------------------------------------------------------------------------
# Dual Encoder (glues both halves together)
# ---------------------------------------------------------------------------

class DualEncoder(nn.Module):
    """
    Dual encoder that projects pose sequences and coaching-cue text into a
    shared L2-normalised embedding space.

    Temperature is learnable (initialised to log(1/0.07) ≈ 2.66, matching CLIP).
    A learnable temperature is preferred over a fixed one because the optimal
    scale depends on the embedding geometry, which itself changes during training.
    Clamping prevents temperature collapse (near-zero → loss spikes).
    """

    def __init__(
        self,
        embed_dim: int = 256,
        lora_rank: int = 8,
        pose_encoder_kwargs: dict | None = None,
        text_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        fixed_temperature: float | None = None,
    ):
        """
        Args:
            fixed_temperature: if set (e.g. 0.07), temperature is a frozen scalar constant.
                               If None (default), temperature is a learnable parameter.
        """
        super().__init__()
        pose_encoder_kwargs = pose_encoder_kwargs or {}
        self.pose_encoder = PoseEncoder(embed_dim=embed_dim, **pose_encoder_kwargs)
        self.text_encoder = TextEncoder(
            model_name=text_model_name, embed_dim=embed_dim, lora_rank=lora_rank
        )

        if fixed_temperature is not None:
            # Register as a buffer (not trained, but saved in state_dict)
            self.register_buffer(
                "log_temperature",
                torch.tensor(math.log(fixed_temperature), dtype=torch.float32),
            )
            self._learnable_temp = False
        else:
            # Learnable log-temperature; initialised to log(1/0.07) ≈ 2.66 (CLIP default)
            self.log_temperature = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))
            self._learnable_temp = True

    @property
    def temperature(self) -> torch.Tensor:
        if self._learnable_temp:
            return self.log_temperature.exp().clamp(min=0.01, max=100.0)
        else:
            return self.log_temperature.exp()  # fixed, no clamp needed

    def encode_pose(self, pose: torch.Tensor) -> torch.Tensor:
        """pose: (B, T, J, 3) → (B, embed_dim) normalised"""
        pose = normalise_pose(pose)
        return self.pose_encoder(pose)

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """→ (B, embed_dim) normalised"""
        return self.text_encoder(input_ids, attention_mask)

    def forward(
        self,
        pose: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            pose_emb:    (B, embed_dim)
            text_emb:    (B, embed_dim)
            temperature: scalar
        """
        pose_emb = self.encode_pose(pose)
        text_emb = self.encode_text(input_ids, attention_mask)
        return pose_emb, text_emb, self.temperature


# ---------------------------------------------------------------------------
# Parameter count utility
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


if __name__ == "__main__":
    # Quick smoke-test
    B, T, J = 4, 30, 17
    pose = torch.randn(B, T, J, 3)

    model = DualEncoder(embed_dim=256, lora_rank=8)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    texts = ["drop your hips lower"] * B
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=64)

    pose_emb, text_emb, temp = model(pose, enc["input_ids"], enc["attention_mask"])
    print(f"pose_emb shape : {pose_emb.shape}")   # (4, 256)
    print(f"text_emb shape : {text_emb.shape}")   # (4, 256)
    print(f"temperature    : {temp.item():.4f}")

    counts = count_parameters(model.pose_encoder)
    print(f"\nPose encoder — total: {counts['total']:,}  trainable: {counts['trainable']:,}")
    assert counts["trainable"] <= 10_000_000, "Pose encoder exceeds 10M param budget!"

    text_counts = count_parameters(model.text_encoder)
    print(f"Text encoder  — total: {text_counts['total']:,}  trainable: {text_counts['trainable']:,}")
    print("\nSmoke-test passed ✓")