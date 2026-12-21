"""MIL losses: top-k ranking, sparsity, temporal smoothness and video-level classification."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def resample_to_segments(features: np.ndarray, num_segments: int = 32) -> np.ndarray:
    """Average consecutive clips into ``num_segments`` segments (training only).

    Segment i covers clips [floor(i*N/S), floor((i+1)*N/S)). Videos shorter than S clips repeat
    clips so every segment has at least one clip.
    """
    n = len(features)
    if n >= num_segments:
        edges = np.floor(np.linspace(0, n, num_segments + 1)).astype(int)
        return np.stack([features[a:b].mean(0) for a, b in zip(edges[:-1], edges[1:])]).astype(np.float32)
    idx = np.floor(np.linspace(0, n, num_segments, endpoint=False)).astype(int)
    return features[idx].astype(np.float32)


def topk_mean(scores: torch.Tensor, k: int) -> torch.Tensor:
    k = min(k, scores.shape[1])
    return scores.topk(k, dim=1).values.mean(dim=1)


def mil_loss(scores_a: torch.Tensor, scores_n: torch.Tensor, logits_a: torch.Tensor, labels_a: torch.Tensor,
             cfg: dict) -> dict[str, torch.Tensor]:
    """scores_*: (B, S) in [0,1]; logits_a: (Ba, S, C); labels_a: (Ba,) class index."""
    k = cfg["topk"]
    top_a, top_n = topk_mean(scores_a, k), topk_mean(scores_n, k)
    # Every anomalous bag is ranked above every normal bag in the batch.
    rank = F.relu(cfg["margin"] - top_a.view(-1, 1) + top_n.view(1, -1)).mean()
    sparsity = scores_a.mean()
    smooth = ((scores_a[:, 1:] - scores_a[:, :-1]) ** 2).mean() if cfg["use_smoothness"] else scores_a.new_zeros(())
    kk = min(k, scores_a.shape[1])
    idx = scores_a.detach().topk(kk, dim=1).indices                                    # (Ba, k)
    top_logits = torch.gather(logits_a, 1, idx.unsqueeze(-1).expand(-1, -1, logits_a.shape[-1])).mean(1)
    cls = F.cross_entropy(top_logits, labels_a)
    total = (rank + cfg["lambda_sparsity"] * sparsity
             + (cfg["lambda_smoothness"] * smooth if cfg["use_smoothness"] else 0.0)
             + cfg["lambda_cls"] * cls)
    return {"total": total, "rank": rank.detach(), "sparsity": sparsity.detach(), "smooth": smooth.detach(),
            "cls": cls.detach()}
