from pathlib import Path

import pytest

from adapter_conformance.models.registry import ModelRegistry, ModuleSpec


def test_model_registry_json_roundtrip(tmp_path: Path) -> None:
    modules = {
        "attn.to_q": ModuleSpec(name="attn.to_q", d_out=64, d_in=64, bias=False),
        "attn.to_out.0": ModuleSpec(name="attn.to_out.0", d_out=64, d_in=64, bias=True),
        "proj_out": ModuleSpec(name="proj_out", d_out=16, d_in=64, bias=False),
    }
    registry = ModelRegistry(
        model_id="test-org/tiny-flux2",
        revision="rev-001",
        config={"num_layers": 1, "guidance_embeds": False},
        modules=modules,
    )

    from_str = ModelRegistry.from_json(registry.to_json())
    assert from_str == registry
    assert from_str.get("attn.to_q").shape == (64, 64)

    snapshot_path = tmp_path / "registry.json"
    registry.save(snapshot_path)
    from_file = ModelRegistry.load(snapshot_path)
    assert from_file == registry


def test_model_registry_get_missing_module_raises_clear_error() -> None:
    spec = ModuleSpec(name="proj_out", d_out=16, d_in=64, bias=False)
    registry = ModelRegistry(
        model_id="test-org/tiny-flux2",
        revision="rev-001",
        config={},
        modules={"proj_out": spec},
    )

    with pytest.raises(KeyError, match=r"unknown\.layer.*test-org/tiny-flux2"):
        registry.get("unknown.layer")


def test_model_registry_validates_invariants() -> None:
    with pytest.raises(ValueError):
        ModuleSpec(name="   ", d_out=64, d_in=64, bias=False)

    with pytest.raises(ValueError):
        ModuleSpec(name="proj_out", d_out=0, d_in=64, bias=False)

    with pytest.raises(ValueError):
        ModuleSpec(name="proj_out", d_out=64, d_in=-4, bias=False)

    valid_spec = ModuleSpec(name="real_name", d_out=32, d_in=32, bias=False)
    with pytest.raises(ValueError):
        ModelRegistry(
            model_id="",
            revision="rev-001",
            config={},
            modules={"real_name": valid_spec},
        )

    with pytest.raises(ValueError):
        ModelRegistry(
            model_id="test-org/tiny-flux2",
            revision="rev-001",
            config={},
            modules={"wrong_name": valid_spec},
        )
