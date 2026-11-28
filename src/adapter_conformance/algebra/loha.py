import torch

from adapter_conformance.algebra.validation import validate_same_dim, validate_tensor


def loha_delta(
    hada_w1_a: torch.Tensor,
    hada_w1_b: torch.Tensor,
    hada_w2_a: torch.Tensor,
    hada_w2_b: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    validate_tensor(hada_w1_a, (None, None), "hada_w1_a")
    validate_tensor(hada_w1_b, (None, None), "hada_w1_b")
    validate_tensor(hada_w2_a, (None, None), "hada_w2_a")
    validate_tensor(hada_w2_b, (None, None), "hada_w2_b")

    validate_same_dim("hada_w1_a", "hada_w1_b", hada_w1_a.shape[1], hada_w1_b.shape[0])
    validate_same_dim("hada_w2_a", "hada_w2_b", hada_w2_a.shape[1], hada_w2_b.shape[0])
    validate_same_dim("hada_w1_a", "hada_w2_a", hada_w1_a.shape[0], hada_w2_a.shape[0])
    validate_same_dim("hada_w1_b", "hada_w2_b", hada_w1_b.shape[1], hada_w2_b.shape[1])

    return scale * (hada_w1_a @ hada_w1_b) * (hada_w2_a @ hada_w2_b)