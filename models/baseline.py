"""Weakly supervised MIL temporal model over clip embeddings.

Input ``(B, T, D)`` clip embeddings. Outputs an anomaly score ``(B, T, 1)`` in [0, 1] and crime
logits ``(B, T, C)`` for the anomaly classes. Every output at step t depends only on steps <= t.

Time-scale design
-----------------
Training resamples each video to 32 segments, so one training step covers ``N / 32`` clips (N is
the video length in clips). Inference runs on native 16-frame clips, one output per clip. If the
same kernel ran on both, a 3-tap convolution would cover about a third of a video in training but
about 1.6 s at inference, and the learned temporal patterns would not transfer.

We make both cases share one structure:

* The convolution and attention take a ``dilation`` argument. Training uses ``dilation=1`` over
  segments. Inference uses ``dilation=s`` over clips, where ``s`` (``segment_clips``) is the median
  number of clips per training segment, measured on the training set and stored in the checkpoint.
* At inference, the input at clip t is first replaced by the causal mean of clips ``t-s+1 .. t``.
  That vector is what a training segment ending at clip t would look like.
* Attention looks back a fixed number of steps (``attn_window``) with a learned bias per step
  offset and no absolute positions, so a video of any length works.

With these three rules the output at clip t equals what the model would produce on a sequence of
segments of length s ending at clip t. Context grows with time causally, and the receptive field
in seconds is close to the one seen in training. The remaining mismatch is that training segment
length varies per video while inference uses a fixed s, which is unavoidable without knowing the
future length of the video.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.constants import ANOMALY_CLASSES

ACTIVATIONS = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}


def causal_moving_average(x: torch.Tensor, window: int) -> torch.Tensor:
    """Mean over the last ``window`` steps (fewer at the start). x: (B, T, D)."""
    if window <= 1:
        return x
    c = torch.cumsum(x, dim=1)
    c = torch.cat([torch.zeros_like(c[:, :1]), c], dim=1)
    T = x.shape[1]
    t = torch.arange(1, T + 1, device=x.device)
    lo = (t - window).clamp(min=0)
    counts = (t - lo).to(x.dtype).view(1, T, 1)
    return (c[:, t] - c[:, lo]) / counts


class CausalConv1d(nn.Module):
    def __init__(self, dim: int, kernel: int):
        super().__init__()
        self.kernel = kernel
        self.weight = nn.Parameter(torch.empty(dim, dim, kernel))
        self.bias = nn.Parameter(torch.zeros(dim))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor, dilation: int = 1) -> torch.Tensor:
        h = x.transpose(1, 2)                                   # (B, H, T)
        h = F.pad(h, ((self.kernel - 1) * dilation, 0))         # left padding only -> causal
        h = F.conv1d(h, self.weight, self.bias, dilation=dilation)
        return h.transpose(1, 2)


class DilatedCausalAttention(nn.Module):
    """Each step attends to itself and ``window - 1`` earlier steps spaced ``dilation`` apart."""

    def __init__(self, dim: int, heads: int, window: int, dropout: float):
        super().__init__()
        assert dim % heads == 0
        self.h, self.dh, self.window = heads, dim // heads, window
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(torch.zeros(heads, window))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, dilation: int = 1, return_weights: bool = False):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).unbind(dim=2)       # (B, T, h, dh)
        offs = torch.arange(self.window, device=x.device) * dilation             # (W,)
        idx = torch.arange(T, device=x.device).view(T, 1) - offs.view(1, -1)     # (T, W)
        valid = idx >= 0
        idx = idx.clamp(min=0)
        kk, vv = k[:, idx], v[:, idx]                                            # (B, T, W, h, dh)
        att = torch.einsum("bthd,btwhd->bthw", q, kk) / math.sqrt(self.dh)
        att = att + self.rel_bias.view(1, 1, self.h, self.window)
        att = att.masked_fill(~valid.view(1, T, 1, self.window), float("-inf"))
        w = self.drop(att.softmax(dim=-1))
        out = torch.einsum("bthw,btwhd->bthd", w, vv).reshape(B, T, D)
        out = self.out(out)
        return (out, w) if return_weights else out


class BaselineMIL(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, conv_kernel: int = 3, attn_heads: int = 4,
                 attn_window: int = 16, ffn_mult: int = 2, dropout: float = 0.3, activation: str = "gelu",
                 num_classes: int = len(ANOMALY_CLASSES)):
        super().__init__()
        act = ACTIVATIONS[activation]
        self.hparams = dict(input_dim=input_dim, hidden_dim=hidden_dim, conv_kernel=conv_kernel,
                            attn_heads=attn_heads, attn_window=attn_window, ffn_mult=ffn_mult,
                            dropout=dropout, activation=activation, num_classes=num_classes)
        self.in_norm = nn.LayerNorm(input_dim)
        self.proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), act(), nn.Dropout(dropout))
        self.conv_norm = nn.LayerNorm(hidden_dim)
        self.conv = CausalConv1d(hidden_dim, conv_kernel)
        self.conv_act = act()
        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.attn = DilatedCausalAttention(hidden_dim, attn_heads, attn_window, dropout)
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, ffn_mult * hidden_dim), act(), nn.Dropout(dropout),
                                 nn.Linear(ffn_mult * hidden_dim, hidden_dim))
        self.drop = nn.Dropout(dropout)
        self.score_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), act(), nn.Dropout(dropout),
                                        nn.Linear(hidden_dim // 2, 1))
        self.cls_head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, segment_clips: int = 1) -> dict[str, torch.Tensor]:
        """x: (B, T, D). ``segment_clips=1`` for training segments; ``s`` for native clips."""
        d = max(1, int(segment_clips))
        x = causal_moving_average(x, d)
        h = self.proj(self.in_norm(x))
        h = h + self.drop(self.conv_act(self.conv(self.conv_norm(h), dilation=d)))
        h = h + self.drop(self.attn(self.attn_norm(h), dilation=d))
        h = h + self.drop(self.ffn(self.ffn_norm(h)))
        return {"scores": torch.sigmoid(self.score_head(h)), "logits": self.cls_head(h)}

    def receptive_field(self, segment_clips: int = 1) -> int:
        """Number of most recent clips that affect the current output."""
        d = max(1, int(segment_clips))
        return (d - 1) + (self.hparams["conv_kernel"] - 1) * d + (self.hparams["attn_window"] - 1) * d + 1

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(input_dim: int, model_cfg: dict) -> BaselineMIL:
    keys = ("hidden_dim", "conv_kernel", "attn_heads", "attn_window", "ffn_mult", "dropout", "activation")
    return BaselineMIL(input_dim=input_dim, **{k: model_cfg[k] for k in keys})


def save_checkpoint(path, model: BaselineMIL, extra: dict) -> None:
    import io

    from utils.io import _atomic_replace

    buf = io.BytesIO()
    torch.save({"state_dict": model.state_dict(), "hparams": model.hparams, "classes": ANOMALY_CLASSES,
                **extra}, buf)
    _atomic_replace(path, lambda f: f.write(buf.getvalue()))


def load_checkpoint(path, device: str = "cpu") -> tuple[BaselineMIL, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("classes") != ANOMALY_CLASSES:
        raise ValueError(f"Checkpoint classes {ck.get('classes')} differ from {ANOMALY_CLASSES}")
    model = BaselineMIL(**ck["hparams"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck
