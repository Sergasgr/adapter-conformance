import pytest
import torch

from adapter_conformance.algebra.lokr import lokr_delta


def test_kronecker_index_convention() -> None:
    torch.manual_seed(0)
    a, c = 2, 3
    b, d = 3, 2
    w1 = torch.rand(a, c, dtype=torch.float64)
    w2 = torch.rand(b, d, dtype=torch.float64)

    delta = lokr_delta(w1, w2)
    assert delta.shape == (a * b, c * d)

    for i in range(a * b):
        for j in range(c * d):
            expected = w1[i // b, j // d] * w2[i % b, j % d]
            assert torch.isclose(delta[i, j], expected, atol=1e-12, rtol=1e-12)


def test_lokr_delta_factorized_matches_dense() -> None:
    torch.manual_seed(0)
    scale = 2.0
    lokr_w1_a = torch.rand(2, 3, dtype=torch.float64)
    lokr_w1_b = torch.rand(3, 4, dtype=torch.float64)
    lokr_w2_a = torch.rand(3, 2, dtype=torch.float64)
    lokr_w2_b = torch.rand(2, 5, dtype=torch.float64)

    w1 = lokr_w1_a @ lokr_w1_b
    w2 = lokr_w2_a @ lokr_w2_b

    dense_delta = lokr_delta(w1, w2, scale)
    factorized_delta = lokr_delta(
        lokr_w1_a=lokr_w1_a,
        lokr_w1_b=lokr_w1_b,
        lokr_w2_a=lokr_w2_a,
        lokr_w2_b=lokr_w2_b,
        scale=scale,
    )
    assert torch.allclose(dense_delta, factorized_delta, atol=1e-12, rtol=1e-12)


def test_lokr_delta_rejects_invalid_inputs() -> None:
    w1 = torch.rand(2, 3, dtype=torch.float64)
    w2 = torch.rand(3, 2, dtype=torch.float64)
    bad_w1_a = torch.rand(2, 3, dtype=torch.float64)
    bad_w1_b = torch.rand(4, 3, dtype=torch.float64)

    with pytest.raises(ValueError, match="does not have the same dim"):
        lokr_delta(lokr_w2=w2, lokr_w1_a=bad_w1_a, lokr_w1_b=bad_w1_b)

    with pytest.raises(ValueError, match="not both"):
        lokr_delta(lokr_w1=w1, lokr_w2=w2, lokr_w1_a=bad_w1_a, lokr_w1_b=bad_w1_b)

    with pytest.raises(ValueError, match="must provide"):
        lokr_delta(lokr_w2=w2)
