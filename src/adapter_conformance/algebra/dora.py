from dataclasses import dataclass

import torch

from adapter_conformance.algebra.lora import _lora_product
from adapter_conformance.algebra.validation import validate_same_dim, validate_tensor


def dora_delta(
    base_weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    magnitude: torch.Tensor,
    scale: float = 1.0,
    axis: int = 1,
) -> torch.Tensor:
    return DoRADelta(lora_a, lora_b, magnitude, scale, axis).dense(
        base_weight=base_weight
    )


@dataclass(frozen=True)
class DoRADelta:
    lora_a: torch.Tensor
    lora_b: torch.Tensor
    magnitude: torch.Tensor
    scale: float = 1.0
    axis: int = 1

    def __post_init__(self) -> None:
        if self.axis not in (0, 1):
            raise ValueError("The valid axis are 0 and 1")
        validate_tensor(self.lora_a, (None, None), "lora_down")
        validate_tensor(self.lora_b, (None, None), "lora_up")
        validate_same_dim(
            "lora_down", "lora_up", self.lora_a.shape[0], self.lora_b.shape[1]
        )
        validate_tensor(self.magnitude, (None,), "dora_magnitude")
        d_out, d_in = self.shape
        if self.axis == 1:
            validate_same_dim("dora_magnitude", "d_out", len(self.magnitude), d_out)
        else:
            validate_same_dim("dora_magnitude", "d_in", len(self.magnitude), d_in)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.lora_b.shape[0], self.lora_a.shape[1])

    def dense(self, base_weight: torch.Tensor | None = None) -> torch.Tensor:
        if base_weight is None:
            raise ValueError("DoRADelta requires base_weight")
        validate_tensor(base_weight, (None, None), "base_weight")
        validate_same_dim(
            "lora_up", "base_weight", self.lora_b.shape[0], base_weight.shape[0]
        )
        validate_same_dim(
            "lora_down", "base_weight", self.lora_a.shape[1], base_weight.shape[1]
        )

        mag = (
            self.magnitude.unsqueeze(1)
            if self.axis == 1
            else self.magnitude.unsqueeze(0)
        )
        v = base_weight + _lora_product(self.lora_a, self.lora_b, self.scale)
        v_norm = torch.linalg.vector_norm(v, dim=self.axis, keepdim=True)
        if torch.any(v_norm == 0):
            raise ValueError("v contains a slice with zero norm")
        w_scaled = (mag / v_norm) * v
        return w_scaled - base_weight