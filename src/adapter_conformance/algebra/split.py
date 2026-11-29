from collections.abc import Sequence
from dataclasses import dataclass

import torch

from adapter_conformance.algebra.base import FactorizedDelta
from adapter_conformance.algebra.validation import validate_same_dim


@dataclass(frozen=True)
class SlicedDelta:
    delta: FactorizedDelta
    axis: int
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.axis not in (0, 1):
            raise ValueError("The valid axis are 0 and 1")
        dim = self.delta.shape[self.axis]
        if not (0 <= self.start < self.end <= dim):
            raise ValueError(
                f"Invalid slice bounds [{self.start}:{self.end}] "
                f"for axis {self.axis} with dim {dim}"
            )

    @property
    def shape(self) -> tuple[int, int]:
        if self.axis == 0:
            return (self.end - self.start, self.delta.shape[1])
        return (self.delta.shape[0], self.end - self.start)

    def dense(self, base_weight: torch.Tensor | None = None) -> torch.Tensor:
        full = self.delta.dense(base_weight=base_weight)
        if self.axis == 0:
            return full[self.start : self.end, :]
        return full[:, self.start : self.end]


def split_delta(
    delta: FactorizedDelta,
    sizes: Sequence[int],
    axis: int = 0,
) -> list[FactorizedDelta]:
    if axis not in (0, 1):
        raise ValueError("The valid axis are 0 and 1")
    if not sizes:
        raise ValueError("Sizes must not be empty")
    for size in sizes:
        if size <= 0:
            raise ValueError(
                "All elements of the sizes sequence must be strictly positive"
            )
    validate_same_dim("sizes_sum", "delta_dim", sum(sizes), delta.shape[axis])

    parts: list[FactorizedDelta] = []
    start = 0
    for size in sizes:
        end = start + size
        parts.append(SlicedDelta(delta=delta, axis=axis, start=start, end=end))
        start = end
    return parts