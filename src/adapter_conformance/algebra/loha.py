from dataclasses import dataclass

import torch

from adapter_conformance.algebra.validation import validate_same_dim, validate_tensor


def loha_delta(
    hada_w1_a: torch.Tensor,
    hada_w1_b: torch.Tensor,
    hada_w2_a: torch.Tensor,
    hada_w2_b: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    return LoHaDelta(hada_w1_a, hada_w1_b, hada_w2_a, hada_w2_b, scale).dense()


@dataclass(frozen=True, eq=False)
class LoHaDelta:
    hada_w1_a: torch.Tensor
    hada_w1_b: torch.Tensor
    hada_w2_a: torch.Tensor
    hada_w2_b: torch.Tensor
    scale: float = 1.0

    def __post_init__(self) -> None:
        validate_tensor(self.hada_w1_a, (None, None), "hada_w1_a")
        validate_tensor(self.hada_w1_b, (None, None), "hada_w1_b")
        validate_tensor(self.hada_w2_a, (None, None), "hada_w2_a")
        validate_tensor(self.hada_w2_b, (None, None), "hada_w2_b")

        validate_same_dim(
            "hada_w1_a", "hada_w1_b", self.hada_w1_a.shape[1], self.hada_w1_b.shape[0]
        )
        validate_same_dim(
            "hada_w2_a", "hada_w2_b", self.hada_w2_a.shape[1], self.hada_w2_b.shape[0]
        )
        validate_same_dim(
            "hada_w1_a", "hada_w2_a", self.hada_w1_a.shape[0], self.hada_w2_a.shape[0]
        )
        validate_same_dim(
            "hada_w1_b", "hada_w2_b", self.hada_w1_b.shape[1], self.hada_w2_b.shape[1]
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (self.hada_w1_a.shape[0], self.hada_w1_b.shape[1])

    def dense(self, base_weight: torch.Tensor | None = None) -> torch.Tensor:
        return self.scale * (self.hada_w1_a @ self.hada_w1_b) * (self.hada_w2_a @ self.hada_w2_b)
