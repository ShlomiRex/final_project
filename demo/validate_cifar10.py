"""
Validation + FID for Experiment 2: CIFAR-10 (local, epoch-50 checkpoint).

1. Prompt sweep (all 10 classes) and guidance sweep grid, seed 422, 50 steps.
2. Steps comparison grid.
3. FID (pytorch-fid, Inception-V3) per guidance scale:
   generates IMAGES_PER_CLASS images per class per guidance scale into
   outputs/experiment_2/generated/guidance_w/<class>/ and compares against
   IMAGES_PER_CLASS real test images per class in fid_real/.

Mirrors notebooks/01_mnist_experiment/metrics3_pytorch_fid.ipynb methodology.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from diffusers import DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
from torchvision.datasets import CIFAR10
import torchvision.transforms as transforms

from config import CHECKPOINTS_DIR, CIFAR10_CLASSES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = ROOT / "outputs" / "experiment_2"
GEN_BASE = OUT / "generated"
IMAGES_PER_CLASS = 25          # per guidance scale (250 imgs/scale; FID caveat: small sample)
GUIDANCE_SCALES = [0, 1, 5, 10, 20, 50]
STEPS_GRID = [10, 25, 50, 100, 250, 500]

GEN_BASE.mkdir(parents=True, exist_ok=True)

unet = None  # loaded below
from models.custom_unet_cifar10 import CustomUNet2DConditionModelCIFAR10

ckpt_path = CHECKPOINTS_DIR / "cifar10_unet_checkpoint_epoch_50.pt"
ckpt = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=False)
unet = CustomUNet2DConditionModelCIFAR10().to(DEVICE)
unet.load_state_dict(ckpt["unet_state_dict"], strict=True)
unet.eval()
te = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE).eval()
tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
print(f"device={DEVICE} epoch={ckpt['epoch']}", flush=True)


@torch.no_grad()
def generate(prompt, guidance_scale, num_inference_steps=50, seed=422, num_images=1):
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    ti = tok([prompt], padding="max_length", max_length=8, truncation=True, return_tensors="pt")
    ce = te(ti.input_ids.to(DEVICE))[0]
    ui = tok([""] * num_images, padding="max_length", max_length=8, return_tensors="pt")
    ue = te(ui.input_ids.to(DEVICE))[0]
    emb = torch.cat([ue, ce])
    lat = torch.randn((num_images, 3, 32, 32), device=DEVICE)
    sched = DDPMScheduler(beta_schedule="squaredcos_cap_v2", num_train_timesteps=1000)
    sched.set_timesteps(num_inference_steps)
    for t in sched.timesteps:
        lmi = sched.scale_model_input(torch.cat([lat] * 2), t)
        p = unet(lmi, t, encoder_hidden_states=emb).sample
        u, c = p.chunk(2)
        lat = sched.step(u + guidance_scale * (c - u), t, lat).prev_sample
    return (lat / 2 + 0.5).clamp(0, 1)


def save_grid(images, titles, path, suptitle=""):
    n = len(images)
    ncols = min(n, 5)
    nrows = (n + ncols - 1) // ncols
    fig, axs = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 2.6 * nrows))
    axs = np.atleast_1d(axs).flatten()
    for ax in axs[n:]:
        ax.axis("off")
    for img, title, ax in zip(images, titles, axs):
        ax.imshow(img); ax.set_title(title, fontsize=8); ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


results = {}

# --- 1. Prompt sweep: one image per class, cfg 5, seed 422 ---
t0 = time.time()
imgs = []
for cls in CIFAR10_CLASSES:
    img = generate(f"A photo of a {cls}", 5.0)
    imgs.append(img[0].permute(1, 2, 0).cpu().numpy())
save_grid(imgs, CIFAR10_CLASSES, OUT / "local_epoch50_samples_seed422.png",
          "CIFAR-10 T2I - all classes (cfg=5, 50 steps, seed 422)")
results["prompt_sweep_s"] = round(time.time() - t0, 1)
print("prompt sweep done", flush=True)

# --- 2. Guidance sweep grid: "A photo of a cat", seed 422 ---
titles, imgs = [], []
for g in GUIDANCE_SCALES:
    img = generate("A photo of a cat", float(g))
    imgs.append(img[0].permute(1, 2, 0).cpu().numpy())
    titles.append(f"w={g}")
save_grid(imgs, titles, OUT / "guidance_sweep_cat_seed422.png",
          "CIFAR-10 guidance sweep - 'A photo of a cat' (seed 422, 50 steps)")
print("guidance sweep done", flush=True)

# --- 3. Steps comparison: cfg 5, seed 422, cat ---
titles, imgs = [], []
for s in STEPS_GRID:
    img = generate("A photo of a cat", 5.0, num_inference_steps=s)
    imgs.append(img[0].permute(1, 2, 0).cpu().numpy())
    titles.append(f"{s} steps")
save_grid(imgs, titles, OUT / "steps_comparison_cat_seed422.png",
          "CIFAR-10 steps comparison - cfg=5, seed 422")
print("steps sweep done", flush=True)

# --- 4. Real reference images (CIFAR-10 test set) for FID ---
real_dir = OUT / "fid_real"
test = CIFAR10(root=str(ROOT / "dataset_cache"), train=False, download=True)
per_class = {c: 0 for c in range(10)}
for img, label in test:
    cls = CIFAR10_CLASSES[label]
    d = real_dir / cls
    d.mkdir(parents=True, exist_ok=True)
    if per_class[label] < IMAGES_PER_CLASS:
        img.save(d / f"real_{per_class[label]}.png")
        per_class[label] += 1
print("real reference images done", flush=True)

# --- 5. Generate image sets per guidance scale for FID ---
fid_gen_dirs = {}
for g in GUIDANCE_SCALES:
    gdir = GEN_BASE / f"guidance_{g}"
    for cls in CIFAR10_CLASSES:
        (gdir / cls).mkdir(parents=True, exist_ok=True)
    n = 0
    for cls in CIFAR10_CLASSES:
        for k in range(IMAGES_PER_CLASS):
            img = generate(f"A photo of a {cls}", float(g))
            u8 = (img[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
            Image.fromarray(u8).save(gdir / cls / f"gen_{k}.png")
            n += 1
        print(f"  w={g}: {cls} done ({n} total)", flush=True)
    fid_gen_dirs[g] = gdir
print("generation sets done", flush=True)

# --- 6. FID per guidance scale (pytorch-fid subprocess, like the notebook) ---
import subprocess

def compute_fid(real: Path, gen: Path) -> float:
    r = subprocess.run(
        [sys.executable, "-m", "pytorch_fid", str(real), str(gen), "--device", "cuda"],
        capture_output=True, text=True)
    if r.returncode != 0:
        print("FID error:", r.stderr[-500:], flush=True)
        return float("nan")
    return float(r.stdout.strip().split()[-1])

fid_scores = {}
for g in GUIDANCE_SCALES:
    fid = compute_fid(real_dir, fid_gen_dirs[g])
    fid_scores[str(g)] = fid
    print(f"FID w={g}: {fid:.2f}", flush=True)

best = min((v, k) for k, v in fid_scores.items())
results["fid_scores"] = fid_scores
results["best_guidance"] = best[1]
results["images_per_class"] = IMAGES_PER_CLASS
(OUT / "fid_results_local.json").write_text(json.dumps(results, indent=2))

valid = {k: v for k, v in fid_scores.items() if v == v}
fig, ax = plt.subplots(figsize=(10, 6))
ks = sorted(valid, key=int)
ax.plot(ks, [valid[k] for k in ks], "b-o", linewidth=2, markersize=8)
bk = min(valid, key=valid.get)
ax.scatter([bk], [valid[bk]], color="red", s=200, zorder=5, label=f"Best: w={bk}, FID={valid[bk]:.2f}")
ax.set_xlabel("Guidance Scale (w)"); ax.set_ylabel("FID (lower is better)")
ax.set_title("CIFAR-10 FID vs Guidance Scale (pytorch-fid, Inception-V3)")
ax.legend(); ax.grid(alpha=0.3)
fig.savefig(OUT / "fid_vs_guidance_local.png", dpi=150, bbox_inches="tight")
print("ALL DONE", flush=True)
print(json.dumps(results, indent=2))
