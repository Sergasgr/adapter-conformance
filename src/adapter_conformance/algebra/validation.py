import torch


def validate_tensor(
    tensor: object,
    expected_shape: tuple[int | None, ...],
    name: str,
    expected_dtype: torch.dtype = torch.float64,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name}: the tensor must be a torch.Tensor type")
    if tensor.dtype != expected_dtype:
        raise TypeError(
            f"{name}: the expected type must be {expected_dtype} (not {tensor.dtype})"
        )
    if tensor.ndim != len(expected_shape):
        raise ValueError(
            f"{name}. Expected dim: {len(expected_shape)}, received dim: {tensor.ndim}"
        )
    for curr, exp in zip(tensor.shape, expected_shape, strict=True):
        if exp is not None and curr != exp:
            raise ValueError(
                f"{name}. Expected shape: {expected_shape}, "
                f"received shape: {tuple(tensor.shape)}"
            )


def validate_same_dim(name_a: str, name_b: str, dim_a: int, dim_b: int) -> None: # poner los name como opcionales? que puedan ser None
    if dim_a != dim_b:
        raise ValueError(
            f"{name_a}: {dim_a} does not have the same dim as {name_b}: {dim_b}"
        )