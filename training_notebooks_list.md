# Training Notebooks — Experiments 1–4

The real training notebooks as they exist on `origin/master` (also present locally
under `C:\Users\Shlomi\Desktop\Projects\final_project\`). All paths below are
relative to the repo root. Auto-saved `.ipynb_checkpoints` copies are excluded.

## CFG usage (verified from the actual notebook code)

Two separate things are called "CFG":

1. **CFG dropout during training** — replacing a percentage of captions with the
   empty string `""` so the model also learns the unconditional distribution
   (this is what makes the guidance scale meaningful at sampling time).
2. **CFG at inference** — the guidance-scale extrapolation in the `inference*`
   notebooks.

| Experiment | CFG dropout during training | Rate | CFG at inference |
|---|---|---|---|
| Exp 1 — MNIST | **No training-time dropout** — `train1_t2i_mnist_cfg.ipynb` encodes every caption conditionally; no empty-string dropout. CFG **is** fully implemented at sampling time in `inference1_t2i_mnist_cfg.ipynb`: it builds conditional + unconditional (`""`) embeddings and applies `noise_pred = uncond + w * (text - uncond)` with an adjustable `guidance_scale` (the same formula as Exps 2–4). | 0 % | Yes — full CFG in `inference1_t2i_mnist_cfg.ipynb` (§ "Generation with Classifier-Free Guidance (CFG)") |
| Exp 2 — CIFAR-10 | **Yes** — `CFG_DROPOUT_PROB = 0.1` | **10 %** | Yes (`guidance_scale=5` default; swept 0–50) |
| Exp 3 — WikiArt | **Yes** — `dropout = 0.1` | **10 %** | Yes (`guidance: 10`) |
| Exp 4 — CelebA-HQ LDM | **Yes** — `CFG_DROPOUT_PROB = 0.1`, applied as `cfg_mask = torch.rand(len(captions)) < CFG_DROPOUT_PROB` | **10 %** | Yes (sweet-spot analysis in `inference4_guidance_scale_sweetspot.ipynb`) |

## Training notebooks

### Experiment 1 — MNIST

| Notebook | Purpose | CFG dropout in training |
|---|---|---|
| `notebooks\01_mnist_experiment\train1_t2i_mnist_cfg.ipynb` | Main training run — produced `checkpoints\train1_unet_checkpoint_epoch_0…20.pt` | Not applied (0 %) |
| `notebooks\01_mnist_experiment\train2_train_mnist_classifier.ipynb` | Auxiliary MNIST classifier training | n/a — classifier, no CFG |

### Experiment 2 — CIFAR-10

| Notebook | Purpose | CFG dropout in training |
|---|---|---|
| `notebooks\02_cifar10_experiment\train1_t2i_cifar10_cfg.ipynb` | Main training run — produced `checkpoints\cifar10_unet_checkpoint_epoch_*.pt`; the run reproduced locally (50 epochs, RTX 3070, final loss 0.0570) | Yes — 10 % (`CFG_DROPOUT_PROB = 0.1`) |

### Experiment 3 — WikiArt

| Notebook | Purpose | CFG dropout in training |
|---|---|---|
| `notebooks\03_wikiart_experiment\train1_t2i_wikiart_cfg.ipynb` | Main training run | Yes — 10 % (`dropout = 0.1`) |
| `notebooks\03_wikiart_experiment\train2_t2i_wikiart_cfg_continue.ipynb` | Continuation run (resumed training, later epochs) | Yes — 10 % (carried over) |
| `notebooks\03_wikiart_experiment\train2_train_wikiart_classifier.ipynb` | Auxiliary WikiArt style-classifier training | n/a — classifier, no CFG |

### Experiment 4 — CelebA-HQ (latent diffusion)

| Notebook | Purpose | CFG dropout in training |
|---|---|---|
| `notebooks\04_celeba_hq_experiment\train1_t2i_celeba_hq_ldm_cfg.ipynb` | First training run | Yes — 10 % |
| `notebooks\04_celeba_hq_experiment\train2_t2i_celeba_hq_ldm_cfg.ipynb` | Second run (resumed/continued) | Yes — 10 % |
| `notebooks\04_celeba_hq_experiment\train3_t2i_celeba_hq_ldm_cfg_500epochs.ipynb` | Final 500-epoch run — produced `celeba_ldm_unet_checkpoint_final.pt` | Yes — 10 % |

## Summary

**9 training notebooks total**: 2 for MNIST, 1 for CIFAR-10, 3 for WikiArt,
3 for CelebA-HQ.

**CFG dropout**: applied at **10 %** in Experiments 2, 3 and 4. Experiment 1 (MNIST)
did **not** use caption dropout during training — its CFG relies solely on the
unconditional prediction computed with the empty prompt at inference time.

Everything else in those folders (`inference*`, `metrics*`, `generate_images`,
`presentation/`) is inference/evaluation, not training.

The condensed presentation versions (training + inference + LaTeX math, one per
experiment) live in `FinalFinalCodeToPresent\`.
