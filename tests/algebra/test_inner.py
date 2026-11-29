import math

import pytest
import torch

from adapter_conformance.algebra.dora import DoRADelta
from adapter_conformance.algebra.inner import frobenius_inner, frobenius_norm
from adapter_conformance.algebra.loha import LoHaDelta
from adapter_conformance.algebra.lokr import LoKrDelta
from adapter_conformance.algebra.lora import LoRADelta


def test_frobenius_inner_matches_trace_formula_for_lora() -> None:
    torch.manual_seed(0)
    d_in = 5
    d_out = 3
    r1 = 2
    r2 = 4
    scale1 = 1.5
    scale2 = -2.0
    lora_a1 = torch.rand(r1, d_in, dtype=torch.float64)
    lora_b1 = torch.rand(d_out, r1, dtype=torch.float64)
    lora_a2 = torch.rand(r2, d_in, dtype=torch.float64)
    lora_b2 = torch.rand(d_out, r2, dtype=torch.float64)
    delta_w1 = LoRADelta(lora_a1, lora_b1, scale1)
    delta_w2 = LoRADelta(lora_a2, lora_b2, scale2)
    expected = (
        scale1
        * scale2
        * torch.trace((lora_b1.T @ lora_b2) @ (lora_a2 @ lora_a1.T)).item()
    )
    assert frobenius_inner(delta_w1, delta_w2) == pytest.approx(
        expected, abs=1e-12, rel=1e-12
    )


def test_frobenius_norm_properties() -> None:
    torch.manual_seed(0)
    d_in = 5
    d_out = 3
    r = 2
    scale = 2.0
    lora_a = torch.rand(r, d_in, dtype=torch.float64)
    lora_b = torch.zeros(d_out, r, dtype=torch.float64)
    assert frobenius_norm(LoRADelta(lora_a, lora_b, scale)) == 0.0

    lora_b_nonzero = torch.rand(d_out, r, dtype=torch.float64)
    delta_w1 = LoRADelta(lora_a, lora_b_nonzero, scale)
    assert frobenius_norm(delta_w1) == pytest.approx(
        math.sqrt(frobenius_inner(delta_w1, delta_w1)), abs=1e-12
    )

    d_unit = LoRADelta(lora_a, lora_b_nonzero, scale=1.0)
    d_scaled = LoRADelta(lora_a, lora_b_nonzero, scale=-3.5)
    assert frobenius_norm(d_scaled) == pytest.approx(
        3.5 * frobenius_norm(d_unit), abs=1e-12
    )


def test_frobenius_inner_across_heterogeneous_adapters() -> None:
    torch.manual_seed(0)
    d_out, d_in, r = 6, 4, 2
    base_weight = torch.rand(d_out, d_in, dtype=torch.float64)
    lora_a = torch.rand(r, d_in, dtype=torch.float64)
    lora_b = torch.rand(d_out, r, dtype=torch.float64)

    lora = LoRADelta(lora_a, lora_b, scale=1.5)
    loha = LoHaDelta(
        torch.rand(d_out, r, dtype=torch.float64),
        torch.rand(r, d_in, dtype=torch.float64),
        torch.rand(d_out, r, dtype=torch.float64),
        torch.rand(r, d_in, dtype=torch.float64),
        scale=1.2,
    )
    lokr = LoKrDelta(
        torch.rand(2, 2, dtype=torch.float64),
        torch.rand(3, 2, dtype=torch.float64),
        scale=0.8,
    )
    dora = DoRADelta(
        lora_a,
        lora_b,
        torch.rand(d_out, dtype=torch.float64) + 0.5,
        scale=1.5,
        axis=1,
    )

    assert frobenius_inner(lora, loha) == pytest.approx(
        frobenius_inner(loha, lora), abs=1e-12
    )
    assert frobenius_inner(loha, lokr) == pytest.approx(
        frobenius_inner(lokr, loha), abs=1e-12
    )
    assert frobenius_inner(
        lokr, dora, base_weight_b=base_weight
    ) == pytest.approx(
        frobenius_inner(dora, lokr, base_weight_a=base_weight), abs=1e-12
    )


def test_frobenius_inner_rejects_mismatched_shapes() -> None:
    d_base = LoRADelta(
        torch.rand(2, 5, dtype=torch.float64),
        torch.rand(3, 2, dtype=torch.float64),
    )
    d_wrong_rows = LoRADelta(
        torch.rand(2, 5, dtype=torch.float64),
        torch.rand(4, 2, dtype=torch.float64),
    )
    d_wrong_cols = LoRADelta(
        torch.rand(2, 6, dtype=torch.float64),
        torch.rand(3, 2, dtype=torch.float64),
    )

    with pytest.raises(ValueError, match="does not have the same dim"):
        frobenius_inner(d_base, d_wrong_rows)

    with pytest.raises(ValueError, match="does not have the same dim"):
        frobenius_inner(d_base, d_wrong_cols)