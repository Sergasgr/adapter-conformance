# adapter-conformance

Checks that LoRA, LoKr, LoHa and DoRA adapters for image models load identically across trainers and loaders (diffusers, ComfyUI).

**Status:** work in progress, v0.1 not released. The adapter algebra (phase 1) is done.

## The problem

Every trainer stores an adapter with its own key names and scale conventions, and every loader reads it with its own. Adapters fail to load, load partially, or load at the wrong strength without any error: see [OneTrainer #1544](https://github.com/Nerogar/OneTrainer/issues/1544), [ComfyUI #12084](https://github.com/Comfy-Org/ComfyUI/issues/12084), [SimpleTuner #2439](https://github.com/bghira/SimpleTuner/issues/2439) and [InvokeAI #10174](https://github.com/invoke-ai/InvokeAI/issues/10174).

## How it works

For every layer, the tool rebuilds the weight delta $\Delta W$ that the trainer intended, asks each loader which delta it actually applies, and compares the two:

| Metric | What it reveals |
|---|---|
| Relative error | Whether the two deltas match |
| Effective scale | A wrong `alpha` or strength |
| Cosine | A delta applied to the wrong layer |

No weights are needed except for DoRA.

## Scope of v0.1

FLUX.2-klein (4B and 9B); LoRA, LoKr, LoHa and DoRA; diffusers as the first loader.

## Roadmap

- [x] Phase 1: adapter algebra
- [ ] Phase 2: model registry for FLUX.2-klein
- [ ] Phase 3: readers for the common adapter formats
- [ ] Phase 4: `check` command and report
- [ ] Phase 5: diffusers probe, `compare` and first compatibility matrix (v0.1)
- [ ] Phase 6: ComfyUI probe
- [ ] Phase 7: export to LoRA with a fidelity–rank curve
- [ ] Phase 8: more models and loaders

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```

Conventions are in [`docs/conventions.md`](docs/conventions.md).

## License

Apache-2.0