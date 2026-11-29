import torch

from adapter_conformance.algebra.base import FactorizedDelta
from adapter_conformance.algebra.validation import validate_same_dim


def frobenius_inner(
    delta_a: FactorizedDelta,
    delta_b: FactorizedDelta,
    base_weight_a: torch.Tensor | None = None,
    base_weight_b: torch.Tensor | None = None,
) -> float:
    validate_same_dim("delta_a", "delta_b", delta_a.shape[0], delta_b.shape[0])
    validate_same_dim("delta_a", "delta_b", delta_a.shape[1], delta_b.shape[1])
    mat_a = delta_a.dense(base_weight=base_weight_a)
    mat_b = delta_b.dense(base_weight=base_weight_b)
    return float(torch.sum(mat_a * mat_b).item())


def frobenius_norm(
    delta: FactorizedDelta,
    base_weight: torch.Tensor | None = None,
) -> float:
    return float(
        torch.linalg.matrix_norm(
            delta.dense(base_weight=base_weight), ord="fro"
        ).item()
    )