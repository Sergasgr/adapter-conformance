import pytest
import torch

from adapter_conformance.algebra.base import FactorizedDelta
from adapter_conformance.algebra.dora import DoRADelta
from adapter_conformance.algebra.inner import frobenius_inner
from adapter_conformance.algebra.lora import LoRADelta
from adapter_conformance.algebra.split import SlicedDelta, split_delta


def test_split_delta_along_rows_and_columns_reconstructs_dense() -> None:
    torch.manual_seed(0)
    d_out, d_in, r = 6, 8, 2
    lora = LoRADelta(
        torch.rand(r, d_in, dtype=torch.float64),
        torch.rand(d_out, r, dtype=torch.float64),
        scale=1.5,
    )

    row_parts = split_delta(lora, [2, 1, 3], axis=0)
    assert len(row_parts) == 3
    assert all(isinstance(part, FactorizedDelta) for part in row_parts)
    assert [part.shape for part in row_parts] == [(2, 8), (1, 8), (3, 8)]
    reconstructed_rows = torch.cat([part.dense() for part in row_parts], dim=0)
    assert torch.allclose(reconstructed_rows, lora.dense(), atol=1e-12, rtol=1e-12)

    col_parts = split_delta(lora, [3, 5], axis=1)
    assert len(col_parts) == 2
    assert all(isinstance(part, FactorizedDelta) for part in col_parts)
    assert [part.shape for part in col_parts] == [(6, 3), (6, 5)]
    reconstructed_cols = torch.cat([part.dense() for part in col_parts], dim=1)
    assert torch.allclose(reconstructed_cols, lora.dense(), atol=1e-12, rtol=1e-12)


def test_split_delta_preserves_dora_coupled_norms() -> None:
    torch.manual_seed(0)
    d_out, d_in, r = 6, 4, 2
    w = torch.rand(d_out, d_in, dtype=torch.float64)
    dora = DoRADelta(
        torch.rand(r, d_in, dtype=torch.float64),
        torch.rand(d_out, r, dtype=torch.float64),
        torch.rand(d_out, dtype=torch.float64) + 0.5,
        scale=1.2,
        axis=1,
    )
    expected_dense = dora.dense(base_weight=w)

    row_parts = split_delta(dora, [2, 4], axis=0)
    reconstructed_rows = torch.cat(
        [part.dense(base_weight=w) for part in row_parts], dim=0
    )
    assert torch.allclose(reconstructed_rows, expected_dense, atol=1e-12, rtol=1e-12)

    col_parts = split_delta(dora, [1, 3], axis=1)
    reconstructed_cols = torch.cat(
        [part.dense(base_weight=w) for part in col_parts], dim=1
    )
    assert torch.allclose(reconstructed_cols, expected_dense, atol=1e-12, rtol=1e-12)


def test_split_delta_interoperates_with_frobenius_inner() -> None:
    torch.manual_seed(0)
    d_out, d_in, r = 6, 4, 2
    lora = LoRADelta(
        torch.rand(r, d_in, dtype=torch.float64),
        torch.rand(d_out, r, dtype=torch.float64),
        scale=1.5,
    )
    parts = split_delta(lora, [2, 4], axis=0)

    sub_0 = LoRADelta(
        torch.rand(r, d_in, dtype=torch.float64),
        torch.rand(2, r, dtype=torch.float64),
    )
    sub_1 = LoRADelta(
        torch.rand(r, d_in, dtype=torch.float64),
        torch.rand(4, r, dtype=torch.float64),
    )
    stacked = LoRADelta(
        torch.eye(d_in, dtype=torch.float64),
        torch.cat([sub_0.dense(), sub_1.dense()], dim=0),
    )

    summed_inner = frobenius_inner(parts[0], sub_0) + frobenius_inner(
        parts[1], sub_1
    )
    assert summed_inner == pytest.approx(
        frobenius_inner(lora, stacked), abs=1e-12
    )


def test_split_delta_rejects_invalid_inputs() -> None:
    lora = LoRADelta(
        torch.rand(2, 4, dtype=torch.float64),
        torch.rand(6, 2, dtype=torch.float64),
    )

    with pytest.raises(ValueError, match="valid axis"):
        split_delta(lora, [3, 3], axis=2)

    with pytest.raises(ValueError, match="empty"):
        split_delta(lora, [], axis=0)

    with pytest.raises(ValueError, match="strictly positive"):
        split_delta(lora, [2, 0, 4], axis=0)

    with pytest.raises(ValueError, match="strictly positive"):
        split_delta(lora, [2, -1, 5], axis=0)

    with pytest.raises(ValueError, match="does not have the same dim"):
        split_delta(lora, [2, 3], axis=0)

    with pytest.raises(ValueError, match="Invalid slice bounds"):
        SlicedDelta(lora, axis=0, start=4, end=4)