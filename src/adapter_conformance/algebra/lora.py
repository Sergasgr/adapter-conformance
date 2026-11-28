import torch

from adapter_conformance.algebra.validation import validate_same_dim, validate_tensor


def lora_delta(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    validate_tensor(lora_a, (None, None), "lora_down")
    validate_tensor(lora_b, (None, None), "lora_up")
    validate_same_dim("lora_down", "lora_up", lora_a.shape[0], lora_b.shape[1])
    return scale * (lora_b @ lora_a)