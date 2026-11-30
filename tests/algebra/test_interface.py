import pytest
import torch

from adapter_conformance.algebra.base import FactorizedDelta
from adapter_conformance.algebra.dora import DoRADelta
from adapter_conformance.algebra.loha import LoHaDelta
from adapter_conformance.algebra.lokr import LoKrDelta
from adapter_conformance.algebra.lora import LoRADelta


def _sample_adapters() -> tuple[list[FactorizedDelta], torch.Tensor]:
    torch.manual_seed(0)
    d_out, d_in, r = 6, 4, 2
    base_weight = torch.rand(d_out, d_in, dtype=torch.float64)
    lora_a = torch.rand(r, d_in, dtype=torch.float64)
    lora_b = torch.rand(d_out, r, dtype=torch.float64)
    magnitude = torch.ones(d_out, dtype=torch.float64)

    adapters: list[FactorizedDelta] = [
        LoRADelta(lora_a, lora_b, scale=1.5),
        LoHaDelta(
            torch.rand(d_out, r, dtype=torch.float64),
            torch.rand(r, d_in, dtype=torch.float64),
            torch.rand(d_out, r, dtype=torch.float64),
            torch.rand(r, d_in, dtype=torch.float64),
            scale=1.5,
        ),
        LoKrDelta(
            torch.rand(2, 2, dtype=torch.float64),
            torch.rand(3, 2, dtype=torch.float64),
            scale=1.5,
        ),
        DoRADelta(lora_a, lora_b, magnitude, scale=1.5, axis=1),
    ]
    return adapters, base_weight


def test_all_adapters_implement_factorized_delta() -> None:
    adapters, _ = _sample_adapters()
    for adapter in adapters:
        assert isinstance(adapter, FactorizedDelta)


def test_adapter_shape_matches_dense_shape() -> None:
    adapters, base_weight = _sample_adapters()
    for adapter in adapters:
        assert adapter.shape == (6, 4)
        assert adapter.dense(base_weight=base_weight).shape == adapter.shape


def test_dora_delta_requires_valid_base_weight() -> None:
    d_out, d_in, r = 3, 5, 2
    dora = DoRADelta(
        torch.rand(r, d_in, dtype=torch.float64),
        torch.rand(d_out, r, dtype=torch.float64),
        torch.ones(d_out, dtype=torch.float64),
    )

    with pytest.raises(ValueError, match="requires base_weight"):
        dora.dense()

    wrong_base = torch.rand(d_out + 1, d_in, dtype=torch.float64)
    with pytest.raises(ValueError, match="does not have the same dim"):
        dora.dense(base_weight=wrong_base)


def test_adapters_validate_on_instantiation() -> None:
    with pytest.raises(ValueError, match="does not have the same dim"):
        LoRADelta(
            torch.rand(2, 5, dtype=torch.float64),
            torch.rand(3, 4, dtype=torch.float64),
        )

    with pytest.raises(ValueError, match="does not have the same dim"):
        LoHaDelta(
            torch.rand(3, 2, dtype=torch.float64),
            torch.rand(4, 5, dtype=torch.float64),
            torch.rand(3, 2, dtype=torch.float64),
            torch.rand(2, 5, dtype=torch.float64),
        )

    with pytest.raises(ValueError, match="does not have the same dim"):
        LoKrDelta.from_factors(
            lokr_w2=torch.rand(3, 2, dtype=torch.float64),
            lokr_w1_a=torch.rand(2, 3, dtype=torch.float64),
            lokr_w1_b=torch.rand(4, 3, dtype=torch.float64),
        )

    with pytest.raises(ValueError, match="does not have the same dim"):
        DoRADelta(
            torch.rand(2, 5, dtype=torch.float64),
            torch.rand(3, 2, dtype=torch.float64),
            torch.ones(5, dtype=torch.float64),
            axis=1,
        )
