"""Frozen per-frame image encoders (spec §5.1). Always eval mode, gradients disabled.

Preprocessing (T1-b, option i): the 224x224 RGB square is made by modern.embed.preprocess (centre square crop
-> bicubic resize to 224), then normalised with the encoder's OWN mean/std read from its HF preprocessing
config. The HF processor's own resize/crop is not used.
"""
from __future__ import annotations

import numpy as np
import torch


class FrozenEncoder:
    def __init__(self, model_id: str, device: str = "cpu", dtype: torch.dtype = torch.float32):
        from transformers import AutoImageProcessor, AutoModel
        proc = AutoImageProcessor.from_pretrained(model_id)
        self.mean = torch.tensor(proc.image_mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(proc.image_std, dtype=torch.float32).view(1, 3, 1, 1)
        model = AutoModel.from_pretrained(model_id, torch_dtype=dtype)
        self.model = getattr(model, "vision_model", model)       # CLIP: keep only the vision tower
        self.model.eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        cfg = getattr(model.config, "vision_config", model.config)
        self.model_id, self.device, self.dtype = model_id, device, dtype
        self.hidden, self.patch = cfg.hidden_size, cfg.patch_size

    @torch.inference_mode()
    def tokens(self, rgb224: np.ndarray) -> torch.Tensor:
        """rgb224: [N,224,224,3] uint8 RGB -> last-layer tokens [N, 1 + P, hidden] (CLS first), float32 on CPU."""
        x = torch.from_numpy(np.ascontiguousarray(rgb224)).permute(0, 3, 1, 2).float() / 255.0
        x = ((x - self.mean) / self.std).to(self.device, self.dtype)
        out = self.model(pixel_values=x)
        return out.last_hidden_state.float().cpu()
