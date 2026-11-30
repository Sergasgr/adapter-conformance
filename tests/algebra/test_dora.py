import pytest
import torch

from adapter_conformance.algebra.dora import dora_delta
from adapter_conformance.algebra.lora import lora_delta


def test_dora_delta_reduces_to_lora_when_magnitude_matches_norm() -> None:
    torch.manual_seed(0)
    d_in = 5
    d_out = 3
    r = 2
    scale = 2.0
    w = torch.rand(d_out, d_in, dtype=torch.float64)
    lora_a = torch.rand(r, d_in, dtype=torch.float64)
    lora_b = torch.rand(d_out, r, dtype=torch.float64)
    v = w + scale * (lora_b @ lora_a)
    magnitude = torch.linalg.vector_norm(v, dim=1, dtype=torch.float64)
    assert torch.allclose(
        lora_delta(lora_a, lora_b, scale),
        dora_delta(w, lora_a, lora_b, magnitude, scale),
        atol=1e-12,
        rtol=1e-12,
    )


def test_dora_delta_is_zero_at_peft_initialization() -> None:
    torch.manual_seed(0)
    d_in = 5
    d_out = 3
    r = 2
    scale = 2.0
    w = torch.rand(d_out, d_in, dtype=torch.float64)
    lora_a = torch.rand(r, d_in, dtype=torch.float64)
    lora_b = torch.zeros(d_out, r, dtype=torch.float64)
    magnitude = torch.linalg.vector_norm(w, dim=1, dtype=torch.float64)
    assert torch.allclose(
        dora_delta(w, lora_a, lora_b, magnitude, scale),
        torch.zeros(d_out, d_in, dtype=torch.float64),
        atol=1e-12,
        rtol=1e-12,
    )


def test_dora_delta_differs_between_row_and_column_axes() -> None:
    torch.manual_seed(0)
    d_in = 5
    d_out = 3
    r = 2
    w = torch.rand(d_out, d_in, dtype=torch.float64)
    lora_a = torch.rand(r, d_in, dtype=torch.float64)
    lora_b = torch.rand(d_out, r, dtype=torch.float64)
    mag_rows = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    mag_cols = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64)
    delta_rows = dora_delta(w, lora_a, lora_b, mag_rows, scale=1.0, axis=1)
    delta_cols = dora_delta(w, lora_a, lora_b, mag_cols, scale=1.0, axis=0)
    assert not torch.allclose(delta_rows, delta_cols)


def test_dora_delta_rejects_invalid_inputs() -> None:
    torch.manual_seed(0)
    d_in = 5
    d_out = 3
    r = 2
    w = torch.rand(d_out, d_in, dtype=torch.float64)
    lora_a = torch.rand(r, d_in, dtype=torch.float64)
    lora_b = torch.rand(d_out, r, dtype=torch.float64)
    magnitude = torch.ones(d_out, dtype=torch.float64)

    with pytest.raises(ValueError, match="valid axis"):
        dora_delta(w, lora_a, lora_b, magnitude, axis=2)

    wrong_mag = torch.ones(d_in, dtype=torch.float64)
    with pytest.raises(ValueError, match="does not have the same dim"):
        dora_delta(w, lora_a, lora_b, wrong_mag, axis=1)

    bad_lora_b = torch.rand(d_out + 1, r, dtype=torch.float64)
    bad_mag = torch.ones(d_out + 1, dtype=torch.float64)
    with pytest.raises(ValueError, match="does not have the same dim"):
        dora_delta(w, lora_a, bad_lora_b, bad_mag, axis=1)

    w_zero_row = w.clone()
    w_zero_row[0] = 0.0
    lora_b_zero = torch.zeros(d_out, r, dtype=torch.float64)
    with pytest.raises(ValueError, match="zero norm"):
        dora_delta(w_zero_row, lora_a, lora_b_zero, magnitude, axis=1)
