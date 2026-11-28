import pytest
import torch

from adapter_conformance.algebra.validation import validate_same_dim, validate_tensor


def test_validate_tensor_accepts_valid_input() -> None:
    tensor = torch.tensor([[1, 2], [3, 4]], dtype=torch.float64)
    validate_tensor(tensor, (2, 2), "lora_A")


def test_validate_tensor_rejects_non_tensor() -> None:
    tensor = [[1, 2], [3, 4]]
    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        validate_tensor(tensor, (2, 2), "lora_A")


def test_validate_tensor_rejects_wrong_dtype() -> None:
    tensor_a = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
    tensor_b = torch.tensor([[5, 6], [7, 8]], dtype=torch.bfloat16)
    with pytest.raises(TypeError, match=r"expected type must be torch\.float64"):
        validate_tensor(tensor_a, (2, 2), "lora_A")
    with pytest.raises(TypeError, match=r"expected type must be torch\.float64"):
        validate_tensor(tensor_b, (2, 2), "lora_B")


def test_validate_tensor_rejects_wrong_ndim() -> None:
    tensor = torch.tensor([[1, 2]], dtype=torch.float64)
    with pytest.raises(ValueError, match="Expected dim: 1, received dim: 2"):
        validate_tensor(tensor, (2,), "lora_A")


def test_validate_tensor_rejects_wrong_shape() -> None:
    tensor = torch.tensor(
        [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], dtype=torch.float64
    )
    with pytest.raises(
        ValueError, match=r"Expected shape: \(4, 3\), received shape: \(3, 4\)"
    ):
        validate_tensor(tensor, (4, 3), "lora_A")


def test_validate_same_dim() -> None:
    validate_same_dim("lora_A", "lora_B", 2, 2)
    with pytest.raises(ValueError, match="does not have the same dim"):
        validate_same_dim("lora_A", "lora_B", 3, 2)