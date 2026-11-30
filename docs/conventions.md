# Conventions

Rules that every module of `adapter_conformance.algebra` follows. Later phases build on them.

## Weights and deltas

- A linear layer computes $y = xW^\top + b$ with $W$ of shape `(d_out, d_in)`, as in `torch.nn.Linear`.
- The effective delta is $\Delta W = W' - W$, where $W'$ is the weight the adapter is meant to produce. It always has the shape of $W$.
- Comparisons between trainers and loaders are made on $\Delta W$ only.

## Precision and validation

- All algebra inputs must be `torch.float64`. Nothing is cast silently: the code that reads adapter files converts to float64 before building a delta.
- `validate_tensor` raises:
  - `TypeError` if the input is not a `torch.Tensor` or has the wrong dtype;
  - `ValueError` if the number of dimensions or a fixed size is wrong.
- `validate_same_dim` raises `ValueError` when two dimensions that must match do not.
- Error messages state what was expected and what was received.

## Scale

The scale $s$ arrives already resolved as a number and is stored on the delta object. The algebra never sees `alpha`, ranks or file formats: turning each format's `alpha` into $s$ happens when the file is read.

## The `FactorizedDelta` contract

Every adapter type is a frozen dataclass that satisfies the `FactorizedDelta` protocol:

- `shape -> (d_out, d_in)`, computed from the factors without materializing $\Delta W$;
- `dense(base_weight=None) -> Tensor`, which returns $\Delta W$ in float64 with that shape.

Additive types ignore `base_weight`. DoRA requires it and raises `ValueError` without it.

The dataclasses are frozen but the tensors are not copied: do not modify a tensor in place after building a delta from it.

## Adapter types

| Class | Factors (shapes) | $\Delta W$ |
|---|---|---|
| `LoRADelta` | `lora_a` $(r, d_{in})$, `lora_b` $(d_{out}, r)$ | $s\,BA$ |
| `LoHaDelta` | `hada_w1_a`, `hada_w2_a` $(d_{out}, r)$; `hada_w1_b`, `hada_w2_b` $(r, d_{in})$ | $s\,(A_1B_1)\odot(A_2B_2)$ |
| `LoKrDelta` | `w1` $(a, c)$, `w2` $(b, d)$, with $d_{out}=ab$, $d_{in}=cd$ | $s\,(w_1 \otimes w_2)$ |
| `DoRADelta` | `lora_a`, `lora_b` as in LoRA, `magnitude` $m$, `axis` | $\operatorname{diag}(m/\lVert V\rVert)\,V - W$, with $V = W + s\,BA$ |

- **LoKr:** `LoKrDelta.from_factors` accepts each factor either full (`lokr_w1`) or factorized (`lokr_w1_a`, `lokr_w1_b`), never both. Factorized factors are multiplied out when the object is built.
- **DoRA `axis`:** the dimension reduced by the norm.
  - `axis=1` normalizes each output row and takes one magnitude per row, shape `(d_out,)`. This is PEFT's convention.
  - `axis=0` normalizes each input column and takes `magnitude` of shape `(d_in,)`.
  - A slice of $V$ with zero norm raises `ValueError`. No epsilon is added.

## Splitting

- `split_delta(delta, sizes, axis)` returns lazy `SlicedDelta` views: `axis=0` splits rows, `axis=1` splits columns.
- `sizes` must be non-empty and strictly positive, and must sum to the size of that axis.
- `SlicedDelta.dense` computes the full delta and slices it, so the split is always exact for every adapter type. For DoRA, pass the **full, unsliced** base weight.

## Inner product and norm

- `frobenius_inner(a, b, base_weight_a=None, base_weight_b=None)` and `frobenius_norm(delta, base_weight=None)` work on dense deltas and return Python floats.
- Shapes must match, otherwise they raise `ValueError`.

## Tests

- float64 everywhere, a fixed seed (`torch.manual_seed`), and tolerances of `1e-12`.
- Non-square shapes, so that transposition errors cannot pass.
- Test names say which property they check.

## Not implemented yet

| Missing | Planned phase |
|---|---|
| Factorized inner products and norms (trace trick for LoRA, factor products for LoKr) | Added when large models need them |
| Exact LoHa → LoRA conversion at rank $r^2$ | Phase 7 |
| Splitting and merging that keep the factorization | Phase 7 |
| Per-module metrics (relative error, effective scale, cosine) and calibrated tolerances | Phase 4 |
