"""Frozen OpenCLIP image/text encoder used for features, contrast prompts and the demo."""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch
from PIL import Image


class ClipEncoder:
    def __init__(self, name: str = "ViT-B-16", pretrained: str = "openai", device: str | None = None,
                 precision: str = "fp16"):
        import open_clip

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained,
                                                                               device=self.device)
        self.model.eval().requires_grad_(False)
        self.tokenizer = open_clip.get_tokenizer(name)
        self.name, self.pretrained = name, pretrained
        self.use_amp = precision == "fp16" and self.device == "cuda"

    def _amp(self):
        return torch.autocast("cuda", dtype=torch.float16) if self.use_amp else nullcontext()

    @property
    def embed_dim(self) -> int:
        return int(self.model.visual.output_dim)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def num_image_parameters(self) -> int:
        return sum(p.numel() for p in self.model.visual.parameters())

    @torch.no_grad()
    def encode_frames(self, frames_rgb: list[np.ndarray]) -> np.ndarray:
        """RGB uint8 frames (H, W, 3) -> L2-normalised embeddings (N, D) float32."""
        if not frames_rgb:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        x = torch.stack([self.preprocess(Image.fromarray(f)) for f in frames_rgb]).to(self.device)
        with self._amp():
            z = self.model.encode_image(x)
        z = torch.nn.functional.normalize(z.float(), dim=-1)
        return z.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def encode_text(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer(texts).to(self.device)
        with self._amp():
            z = self.model.encode_text(tokens)
        z = torch.nn.functional.normalize(z.float(), dim=-1)
        return z.cpu().numpy().astype(np.float32)
