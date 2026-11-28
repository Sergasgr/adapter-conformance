import pytest
import torch

from adapter_conformance.algebra.lora import lora_delta


def test_lora_delta_hand_calculated() -> None:
    lora_a = torch.tensor([[1, 2, 3]], dtype=torch.float64)
    lora_b = torch.tensor([[1], [2]], dtype=torch.float64)
    scale = 2.0
    expected = torch.tensor([[2, 4, 6], [4, 8, 12]], dtype=torch.float64)
    assert torch.allclose(
        expected, lora_delta(lora_a, lora_b, scale), atol=1e-12, rtol=1e-12
    )


def test_lora_delta_matches_linear_forward() -> None:
    torch.manual_seed(0)
    batch = 4
    d_in = 5
    d_out = 3
    r = 2
    x = torch.rand(batch, d_in, dtype=torch.float64)
    w = torch.rand(d_out, d_in, dtype=torch.float64)
    lora_a = torch.rand(r, d_in, dtype=torch.float64)
    lora_b = torch.rand(d_out, r, dtype=torch.float64)
    scale = 2.0
    delta_w = lora_delta(lora_a, lora_b, scale)
    assert torch.allclose(
        x @ (w + delta_w).T,
        x @ w.T + scale * (x @ lora_a.T) @ lora_b.T,
        atol=1e-12,
        rtol=1e-12,
    )


def test_lora_delta_rejects_incompatible_ranks() -> None:
    lora_a = torch.rand(2, 5, dtype=torch.float64)
    lora_b = torch.rand(3, 4, dtype=torch.float64)
    with pytest.raises(ValueError, match="does not have the same dim"):
        lora_delta(lora_a, lora_b)