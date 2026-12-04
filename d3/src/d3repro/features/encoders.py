"""Frozen per-frame encoders -> [N, D] features.

Reference: models/D3_model.py (Zig-HS/D3 @ c798fbc). Transformers use `pooler_output`
(:66-68); CNNs drop the classifier head and flatten (:43-61). Inference runs in float32
like the repo; features are returned as float16 for caching.
"""
from __future__ import annotations

import d3repro  # noqa: F401  (sets HF_HOME / TORCH_HOME before any download)

import numpy as np
import torch

HF_IDS = {
    "xclip-b16": "microsoft/xclip-base-patch16",
    "xclip-b32": "microsoft/xclip-base-patch32",
    "clip-b16": "openai/clip-vit-base-patch16",
    "dinov2-b": "facebook/dinov2-base",
    "dinov2-l": "facebook/dinov2-large",
}


def pick_device(pref: str | None = None) -> torch.device:
    if pref:
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FrameEncoder:
    def __init__(self, name: str = "xclip-b16", device: str | None = None, batch_size: int = 64):
        self.name = name
        self.device = pick_device(device)
        self.batch_size = batch_size
        self.is_transformer = name in HF_IDS
        self.model = self._build(name).to(self.device).eval()
        self.model.requires_grad_(False)
        # XCLIP's vision tower exchanges "message tokens" across groups of num_frames (=8)
        # consecutive images in the batch (modeling_x_clip.py:468-470). The repo feeds one
        # video's T in {8,16} frames per call, i.e. groups [0-7], [8-15]. Keep that grouping.
        self.group = getattr(self.model.config, "num_frames", 1) if name.startswith("xclip") else 1
        if self.batch_size % self.group:
            raise ValueError(f"batch_size must be a multiple of {self.group}")

    @staticmethod
    def _build(name: str) -> torch.nn.Module:
        if name.startswith("xclip"):
            from transformers import XCLIPVisionModel
            return XCLIPVisionModel.from_pretrained(HF_IDS[name])
        if name.startswith("clip"):
            from transformers import CLIPVisionModel
            return CLIPVisionModel.from_pretrained(HF_IDS[name])
        if name.startswith("dinov2"):
            from transformers import AutoModel
            return AutoModel.from_pretrained(HF_IDS[name])
        if name == "resnet18":
            import torchvision.models as tvm
            m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)  # == pretrained=True
            return torch.nn.Sequential(*list(m.children())[:-1])
        raise ValueError(f"unknown encoder {name!r}")

    @property
    def dim(self) -> int:
        return int(self.encode(np.zeros((self.group, 3, 224, 224), np.float32)).shape[1])

    @torch.no_grad()
    def encode(self, frames: np.ndarray) -> np.ndarray:
        """frames: [N, 3, 224, 224] float32 (already normalized) -> [N, D] float16.

        For XCLIP, pass ONE video per call (N = T); N must be a multiple of 8.
        """
        if len(frames) % self.group:
            raise ValueError(f"{self.name} needs N % {self.group} == 0 frames, got {len(frames)}")
        outs = []
        for i in range(0, len(frames), self.batch_size):
            x = torch.from_numpy(np.ascontiguousarray(frames[i: i + self.batch_size])).to(self.device)
            if self.is_transformer:
                y = self.model(pixel_values=x).pooler_output
            else:
                y = self.model(x)
            outs.append(y.reshape(y.shape[0], -1).float().cpu().numpy())
        return np.concatenate(outs).astype(np.float16)
