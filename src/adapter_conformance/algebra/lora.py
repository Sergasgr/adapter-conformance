from dataclasses import dataclass

import torch

from adapter_conformance.algebra.validation import validate_same_dim, validate_tensor


def _lora_product(lora_a, lora_b, scale):
    return scale * (lora_b @ lora_a)


def lora_delta(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    return LoRADelta(lora_a, lora_b, scale).dense()


@dataclass(frozen=True, eq=False)
class LoRADelta:
    lora_a: torch.Tensor
    lora_b: torch.Tensor
    scale: float = 1.0

    def __post_init__(self) -> None:
        validate_tensor(self.lora_a, (None, None), "lora_down")
        validate_tensor(self.lora_b, (None, None), "lora_up")
        validate_same_dim("lora_down", "lora_up", self.lora_a.shape[0], self.lora_b.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.lora_b.shape[0], self.lora_a.shape[1])

    def dense(self, base_weight: torch.Tensor | None = None) -> torch.Tensor:
        return _lora_product(self.lora_a, self.lora_b, self.scale)
