from dataclasses import dataclass

import torch

from adapter_conformance.algebra.validation import validate_same_dim, validate_tensor


def _resolve_factor(
    w: torch.Tensor | None,
    w_a: torch.Tensor | None,
    w_b: torch.Tensor | None,
    name: str,
) -> torch.Tensor:
    if w is not None:
        if w_a is not None or w_b is not None:
            raise ValueError(
                f"{name}: provide either full matrix or factorized pair, not both"
            )
        validate_tensor(w, (None, None), name)
        return w

    if w_a is not None and w_b is not None:
        validate_tensor(w_a, (None, None), f"{name}_a")
        validate_tensor(w_b, (None, None), f"{name}_b")
        validate_same_dim(f"{name}_a", f"{name}_b", w_a.shape[1], w_b.shape[0])
        return w_a @ w_b

    raise ValueError(
        f"{name}: must provide either full matrix or both factorized matrices"
    )


def lokr_delta(
    lokr_w1: torch.Tensor | None = None,
    lokr_w2: torch.Tensor | None = None,
    scale: float = 1.0,
    *,
    lokr_w1_a: torch.Tensor | None = None,
    lokr_w1_b: torch.Tensor | None = None,
    lokr_w2_a: torch.Tensor | None = None,
    lokr_w2_b: torch.Tensor | None = None,
) -> torch.Tensor:
    return LoKrDelta.from_factors(
        lokr_w1=lokr_w1,
        lokr_w2=lokr_w2,
        scale=scale,
        lokr_w1_a=lokr_w1_a,
        lokr_w1_b=lokr_w1_b,
        lokr_w2_a=lokr_w2_a,
        lokr_w2_b=lokr_w2_b,
    ).dense()


@dataclass(frozen=True)
class LoKrDelta:
    w1: torch.Tensor
    w2: torch.Tensor
    scale: float = 1.0

    def __post_init__(self) -> None:
        validate_tensor(self.w1, (None, None), "lokr_w1")
        validate_tensor(self.w2, (None, None), "lokr_w2")

    @property
    def shape(self) -> tuple[int, int]:
        return (
            self.w1.shape[0] * self.w2.shape[0],
            self.w1.shape[1] * self.w2.shape[1],
        )

    def dense(self, base_weight: torch.Tensor | None = None) -> torch.Tensor:
        return self.scale * torch.kron(self.w1, self.w2)

    @classmethod
    def from_factors(
        cls,
        lokr_w1: torch.Tensor | None = None,
        lokr_w2: torch.Tensor | None = None,
        scale: float = 1.0,
        *,
        lokr_w1_a: torch.Tensor | None = None,
        lokr_w1_b: torch.Tensor | None = None,
        lokr_w2_a: torch.Tensor | None = None,
        lokr_w2_b: torch.Tensor | None = None,
    ) -> "LoKrDelta":
        w1 = _resolve_factor(lokr_w1, lokr_w1_a, lokr_w1_b, "lokr_w1")
        w2 = _resolve_factor(lokr_w2, lokr_w2_a, lokr_w2_b, "lokr_w2")
        return cls(w1=w1, w2=w2, scale=scale)