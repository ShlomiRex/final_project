# MNIST Demo — Verification Report (Experiment 1)

Date: 2026-12-18 · Machine: Windows 11, RTX 3070 8GB (driver 610.88), CUDA via PyTorch 2.14.1+cu126

## Checkpoint provenance

- File: `checkpoints/train1_unet_checkpoint_epoch_20.pt` (38,431,543 bytes, local copy of the HPC run from `/home/doshlom4/work/final_project/`)
- Contents: `{"unet_state_dict", "epoch"}` — `epoch: 20`, i.e. the completed 20-epoch run (`TRAIN_CONFIG.num_epochs = 20`)
- Loaded with `load_state_dict(..., strict=True)` — **strict validation passed**, 3,140,385 parameters (matches the 3.14M in the training notebook)
- No retraining, no weight substitution. Text encoder: frozen `openai/clip-vit-base-patch32` (text tower only; the vision-tower UNEXPECTED keys are the unused half of the pretrained CLIP checkpoint, same as on the HPC)
- Architecture untouched: `models/custom_unet.py` unchanged

## Environment

- Python 3.10.19 in `.venv310/` (uv-managed), CUDA available: yes (GPU: NVIDIA GeForce RTX 3070)
- Pinned deps: `demo/requirements-lock.txt` (torch 2.14.1+cu126, diffusers 0.41.0, transformers 5.20.2, gradio 6.34.0)
- `config.py`: only `PROJECT_ROOT` changed — hardcoded `/home/doshlom4/work/final_project` → repo-relative `Path(__file__).resolve().parent`. Nothing else.

## Inference performance (GPU, 50 steps, 1 image, CFG=5)

- 50-step generation: **1.62 / 1.62 / 1.69 s** (three consecutive runs, ~31 steps/s)
- Inference happens on the DDPMScheduler full loop (exact notebook behavior preserved)

## Validation results (seed 422 unless noted; outputs in `outputs/demo_validation/`)

Prompt sweep (cfg=5, 50 steps): digit 0, 3, 5, 9 produce recognizable MNIST-style digits.
`The number seven`, `A large handwritten digit 2` and `A cat` are out-of-distribution →
digit-like textures, as expected from the training captions.

Guidance sweep (`guidance_sweep_seed422.png`), prompt "A handwritten digit 5":
- w=0: unconditional sample — unrecognizable shape (CFG collapses to uncond branch)
- w=1: weak conditional, malformed digit
- w=5–20: clean, sharp "5" — best operating range
- w=50: oversaturated stroke + heavy noise (over-guidance)

Steps comparison (`steps_comparison_seed422.png`), same seed, w=5:
- 10 steps: blurry/unformed; 25 steps: mostly formed; 50–500: stable and visually equivalent.
- More than ~50 steps yields little visible improvement (typical of squaredcos DDPM) at 10× the time.

## Limitations / inconsistencies found in the original implementation (documented, not changed)

1. `TOKENIZER_MAX_LENGTH = 8` — prompts are hard-truncated at 8 CLIP tokens; anything longer is silently cut.
2. Guidance scale 0 makes the "text" branch irrelevant (pure unconditional generation) — the slider's low end is degenerate but matches the notebook.
3. In the notebook, the seed is set once *outside* `generate_image`, so each successive notebook call continues the RNG stream; the demo sets the seed once per Generate click for reproducibility (a click with the same seed+settings reproduces the same image deterministically on this GPU).
4. Prompt captions during training had a stray leading quote (`'"A handwritten digit 1'`) in one notebook cell; inference uses clean prompts, matching the notebook's generation cells.
5. Pixel-space diffusion, no VAE; output is 28×28 grayscale, upscaled on-screen with nearest-neighbor only (saved PNGs remain 28×28).

## How to run

```powershell
powershell -ExecutionPolicy Bypass -File .\run_mnist_demo.ps1   # http://127.0.0.1:7860
```

All work is local; nothing was committed or pushed.
