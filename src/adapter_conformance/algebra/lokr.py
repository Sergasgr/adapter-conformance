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
    w1 = _resolve_factor(lokr_w1, lokr_w1_a, lokr_w1_b, "lokr_w1")
    w2 = _resolve_factor(lokr_w2, lokr_w2_a, lokr_w2_b, "lokr_w2")
    return scale * torch.kron(w1, w2)