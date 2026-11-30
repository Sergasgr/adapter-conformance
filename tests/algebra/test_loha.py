import pytest
import torch

from adapter_conformance.algebra.loha import loha_delta


def test_loha_delta_matches_explicit_element_formula() -> None:
    torch.manual_seed(0)
    d_in = 5
    d_out = 3
    r = 2
    scale = 2.0

    hada_w1_a = torch.rand(d_out, r, dtype=torch.float64)
    hada_w1_b = torch.rand(r, d_in, dtype=torch.float64)
    hada_w2_a = torch.rand(d_out, r, dtype=torch.float64)
    hada_w2_b = torch.rand(r, d_in, dtype=torch.float64)

    delta_w = loha_delta(hada_w1_a, hada_w1_b, hada_w2_a, hada_w2_b, scale)

    i, j = 1, 3
    branch_1 = sum(hada_w1_a[i, k] * hada_w1_b[k, j] for k in range(r))
    branch_2 = sum(hada_w2_a[i, k] * hada_w2_b[k, j] for k in range(r))
    expected_ij = scale * branch_1 * branch_2

    assert torch.isclose(delta_w[i, j], expected_ij, atol=1e-12, rtol=1e-12)


def test_loha_delta_rejects_mismatched_shapes() -> None:
    w1_a = torch.rand(3, 2, dtype=torch.float64)
    w1_b = torch.rand(2, 5, dtype=torch.float64)
    w2_a = torch.rand(3, 2, dtype=torch.float64)
    w2_b = torch.rand(2, 5, dtype=torch.float64)

    bad_rank_b = torch.rand(4, 5, dtype=torch.float64)
    with pytest.raises(ValueError, match="does not have the same dim"):
        loha_delta(w1_a, bad_rank_b, w2_a, w2_b)

    bad_out_a = torch.rand(4, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="does not have the same dim"):
        loha_delta(w1_a, w1_b, bad_out_a, w2_b)
