"""Store a fine-tuned model as small differences from the published one.

Fine-tuning changes each weight by about one percent. Those changes are rounded to
15 steps per matrix row, which takes 4 bits a weight, so 43 million trained weights
fit in 22 MB. The files are small enough to live in the repository.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

STEPS = 7  # differences are stored as whole numbers from -7 to 7


def pack(change: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two 4-bit numbers per byte, and the size of a step for each row."""
    step = (change.abs().amax(dim=1, keepdim=True) / STEPS).clamp_min(1e-12)
    numbers = ((change / step).round() + STEPS).to(torch.uint8).flatten()
    if len(numbers) % 2:
        numbers = torch.cat([numbers, numbers.new_zeros(1)])
    return numbers[::2] * 16 + numbers[1::2], step


def unpack(packed: torch.Tensor, step: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    numbers = torch.stack([packed // 16, packed % 16], dim=1).flatten()[: shape.numel()]
    return (numbers.float() - STEPS).reshape(shape) * step


def save_changes(published: dict[str, torch.Tensor], trained: dict[str, torch.Tensor], folder: Path) -> None:
    """Write one file per model layer, plus one for the rest."""
    files: dict[str, dict[str, torch.Tensor]] = {}
    for name, value in trained.items():
        layer = re.search(r"layer\.(\d+)\.", name)
        tensors = files.setdefault(f"layer{layer.group(1)}" if layer else "other", {})
        change = value.float() - published[name].float()
        if change.ndim == 2:
            tensors[f"{name}:packed"], tensors[f"{name}:step"] = pack(change)
        else:
            tensors[f"{name}:change"] = change
    folder.mkdir(parents=True, exist_ok=True)
    for name, tensors in files.items():
        save_file({k: v.contiguous() for k, v in tensors.items()}, folder / f"{name}.safetensors")


def apply_changes(model: torch.nn.Module, folder: Path) -> None:
    """Turn the published model into the trained one, in place."""
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No trained weights in {folder}")
    weights = dict(model.named_parameters())
    with torch.no_grad():
        for file in files:
            tensors = load_file(file)
            for key, value in tensors.items():
                name, part = key.rsplit(":", 1)
                if part == "step":
                    continue
                if name not in weights:
                    raise ValueError(f"{file} was not trained from this model")
                weights[name] += value if part == "change" else unpack(value, tensors[f"{name}:step"], weights[name].shape)
