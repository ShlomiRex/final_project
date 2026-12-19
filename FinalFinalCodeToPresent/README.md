# Final Code — All Experiments (Training + Inference)

Presentation-ready notebooks covering all four MSc experiments. The diffusion math
(forward noising, training objective, classifier-free guidance) is documented with
LaTeX in each notebook.

| Notebook | Experiment | Data | Model | Trained on |
|---|---|---|---|---|
| `experiment1_mnist_t2i_diffusion.ipynb` | MNIST 28x28 grayscale | 60k digits | 3.14M-param conditional U-Net | HPC (A100), 20 epochs |
| `experiment2_cifar10_t2i_diffusion.ipynb` | CIFAR-10 32x32 RGB | 50k images | 35.5M-param conditional U-Net | locally (RTX 3070), 50 epochs |
| `experiment3_wikiart_t2i_diffusion.ipynb` | WikiArt 128x128 RGB, 27 styles | ~15 GB streaming | large conditional U-Net | HPC (A100), 100 epochs |
| `experiment4_celebahq_ldm_diffusion.ipynb` | CelebA-HQ 256x256 faces (latent diffusion) | 30k faces | U-Net on VAE latents (32x32x4) | HPC (A100), 500 epochs |

All four share the same core recipe: frozen CLIP text conditioning + DDPM
(squaredcos_cap_v2, T=1000) + classifier-free guidance (10% caption dropout in training).

## Run

1. Create the environment once (from repo root):
   `uv venv .venv310 --python 3.10` then install `demo/requirements-lock.txt`
   (Experiment 4 additionally needs the `datasets` and `pytorch-fid` packages).
2. Launch Jupyter from the repo root: `.venv310\Scripts\python.exe -m jupyter lab`
3. Cells run top-to-bottom on GPU (RTX 3070) or CPU. Checkpoints for experiments 1–2
   load with strict validation from `checkpoints/`; experiment 3–4 checkpoints live on
   the HPC — training cells are optional (`TRAIN = False` by default).

Interactive point-and-click versions of the inference live in the Gradio apps
(`run_mnist_demo.ps1`, `demo/cifar10_demo_app.py`).
