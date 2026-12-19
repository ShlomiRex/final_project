# MNIST Demo — Windows Setup Instructions

Local interactive inference for Experiment 1 (MNIST text-to-image with CFG).

## One-time setup

1. Create the Python 3.10 environment (uses [uv](https://docs.astral.sh/uv/); any Python 3.10 works):

   ```powershell
   uv venv .venv310 --python 3.10
   uv pip install --python .venv310/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
   uv pip install --python .venv310/Scripts/python.exe diffusers transformers gradio accelerate pillow matplotlib scipy
   ```

   CPU-only machine: drop the `--index-url` flag and install plain `torch` (works, just slower).

2. The trained checkpoint must exist at `checkpoints/train1_unet_checkpoint_epoch_20.pt`
   (epoch-20 model, ~38 MB, already in the repo's checkpoints/ dir locally).

## Launch

```powershell
powershell -ExecutionPolicy Bypass -File .\run_mnist_demo.ps1
```

Browser opens at http://127.0.0.1:7860. Models load once at startup (~10 s);
each generation runs entirely on your machine.

## Files

- `run_mnist_demo.ps1` — launcher (repo root)
- `demo/mnist_demo_app.py` — Gradio app (mirrors `notebooks/01_mnist_experiment/inference1_t2i_mnist_cfg.ipynb`)
- `demo/requirements-lock.txt` — pinned dependencies
- `demo/VERIFICATION_REPORT.md` — checkpoint provenance, validation runs, performance
- Saved images go to `outputs/demo_saved/` as original 28x28 PNGs

## Notes / known limitations of the original implementation

- The training notebook tokenizes with `max_length=8`; prompts are truncated hard
  past 8 CLIP tokens ("A handwritten digit 5" is exactly at the limit; longer
  prompts get cut).
- Guidance scale 0 degenerates to unconditional sampling (CFG formula collapses
  to the uncond branch), matching the notebook.
- The model only saw digit captions during training; arbitrary prompts
  ("A cat", "The number seven") are out-of-distribution and produce
  digit-like textures at best.
- Seeds are set once per generation (not per diffusion step), matching the
  notebook's reproducibility convention; DDPM with a fixed seed and fixed
  step count is deterministic on the same device.
