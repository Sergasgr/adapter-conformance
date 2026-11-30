import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self


@dataclass(frozen=True)
class ModuleSpec:
    name: str
    d_out: int
    d_in: int
    bias: bool

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("A module name must be specified")
        if self.d_out <= 0 or self.d_in <= 0:
            raise ValueError("d_out and d_in must be greater than 0")

    @property
    def shape(self) -> tuple[int, int]:
        return (self.d_out, self.d_in)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "d_out": self.d_out, "d_in": self.d_in, "bias": self.bias}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        return cls(
            name=str(data["name"]),
            d_out=int(data["d_out"]),
            d_in=int(data["d_in"]),
            bias=bool(data["bias"]),
        )


@dataclass(frozen=True)
class ModelRegistry:
    model_id: str
    revision: str
    config: dict[str, Any]
    modules: dict[str, ModuleSpec]

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id must not be empty")
        for module_name, spec in self.modules.items():
            if module_name != spec.name:
                raise ValueError("Module name must match spec module name")

    def get(self, name: str) -> ModuleSpec:
        if name not in self.modules:
            raise KeyError(f"{name} does not exist in {self.model_id} model")
        return self.modules[name]

    def to_json(self) -> str:
        payload = {
            "model_id": self.model_id,
            "revision": self.revision,
            "config": self.config,
            "modules": {k: v.to_dict() for k, v in self.modules.items()},
        }
        return json.dumps(payload, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> Self:
        data = json.loads(raw)
        return cls(
            model_id=str(data["model_id"]),
            revision=str(data["revision"]),
            config=data["config"],
            modules={k: ModuleSpec.from_dict(v) for k, v in data["modules"].items()},
        )

    def save(self, path: Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
