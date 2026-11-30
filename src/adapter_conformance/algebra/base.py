from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class FactorizedDelta(Protocol):
    @property
    def shape(self) -> tuple[int, int]: ...

    def dense(self, base_weight: torch.Tensor | None = None) -> torch.Tensor: ...
