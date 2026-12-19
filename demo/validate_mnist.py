"""Validation runs for the MNIST demo — mirrors the notebook inference exactly."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
from diffusers import DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer

from config import CHECKPOINTS_DIR
from models.custom_unet import CustomUNet2DConditionModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = ROOT / "outputs" / "demo_validation"
OUT.mkdir(parents=True, exist_ok=True)

unet = CustomUNet2DConditionModel().to(DEVICE)
ckpt = torch.load(str(CHECKPOINTS_DIR / "train1_unet_checkpoint_epoch_20.pt"),
                  map_location=DEVICE, weights_only=False)
unet.load_state_dict(ckpt["unet_state_dict"], strict=True)
unet.eval()
te = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE).eval()
tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
print(f"device={DEVICE} epoch={ckpt['epoch']}")


@torch.no_grad()
def generate(prompt, guidance_scale, num_inference_steps, seed, num_images=1):
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    ti = tok([prompt], padding="max_length", max_length=8, truncation=True, return_tensors="pt")
    ce = te(ti.input_ids.to(DEVICE))[0]
    ui = tok([""] * num_images, padding="max_length", max_length=8, return_tensors="pt")
    ue = te(ui.input_ids.to(DEVICE))[0]
    emb = torch.cat([ue, ce])
    latents = torch.randn((num_images, 1, 28, 28), device=DEVICE)
    sched = DDPMScheduler(beta_schedule="squaredcos_cap_v2", num_train_timesteps=1000)
    sched.set_timesteps(num_inference_steps)
    t0 = time.time()
    for t in sched.timesteps:
        lmi = sched.scale_model_input(torch.cat([latents] * 2), t)
        npred = unet(lmi, t, encoder_hidden_states=emb).sample
        u, c = npred.chunk(2)
        npred = u + guidance_scale * (c - u)
        latents = sched.step(npred, t, latents).prev_sample
    dt = time.time() - t0
    img = (latents / 2 + 0.5).clamp(0, 1).squeeze(1).cpu().numpy()
    return img, dt


def save_grid(images, titles, path, ncols=None):
    n = len(images)
    ncols = ncols or min(n, 6)
    nrows = (n + ncols - 1) // ncols
    fig, axs = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 2.6 * nrows))
    axs = [axs] if n == 1 else axs.flatten()
    for ax in axs[n:]:
        ax.axis("off")
    for img, title, ax in zip(images, titles, axs):
        ax.imshow((img * 255).round().astype("uint8"), cmap="gray")
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


results = []

# --- 1. Prompt validation: prompts x {cfg 5}, seed 422, 50 steps ---
prompts = ["A handwritten digit 0", "A handwritten digit 3", "A handwritten digit 5",
           "A handwritten digit 9", "The number seven", "A large handwritten digit 2",
           "A cat", ""]
for p in prompts:
    img, dt = generate(p, 5.0, 50, 422)
    results.append({"prompt": p, "cfg": 5, "steps": 50, "seed": 422, "time_s": round(dt, 2)})
    Image.fromarray((img[0] * 255).round().astype("uint8"), mode="L").save(
        OUT / (f"prompt_{p.replace(' ', '_') or 'empty'}.png").replace('"', ""))
print("prompt sweep done")

# --- 2. Guidance sweep: cfg in {0,1,5,10,20,50} x digit-5, seed 422 ---
gs_titles, gs_imgs = [], []
for g in [0, 1, 5, 10, 20, 50]:
    img, dt = generate("A handwritten digit 5", float(g), 50, 422)
    results.append({"prompt": "A handwritten digit 5", "cfg": g, "steps": 50, "seed": 422,
                    "time_s": round(dt, 2)})
    gs_imgs.append(img[0])
    gs_titles.append(f"w={g}")
save_grid(gs_imgs, gs_titles, OUT / "guidance_sweep_seed422.png")
print("guidance sweep done")

# --- 3. Steps comparison: steps in {10, 25, 50, 100, 250, 500}, cfg 5, seed 422 ---
st_titles, st_imgs = [], []
for s in [10, 25, 50, 100, 250, 500]:
    img, dt = generate("A handwritten digit 5", 5.0, s, 422)
    results.append({"prompt": "A handwritten digit 5", "cfg": 5, "steps": s, "seed": 422,
                    "time_s": round(dt, 2)})
    st_imgs.append(img[0])
    st_titles.append(f"{s} steps")
save_grid(st_imgs, st_titles, OUT / "steps_comparison_seed422.png")
print("steps sweep done")

# --- 4. Prompt x guidance grid (all prompts, all guidance scales, seed 422) ---
allg = [0, 1, 5, 10, 20, 50]
for p in prompts:
    imgs, titles = [], []
    for g in allg:
        img, _ = generate(p, float(g), 50, 422)
        imgs.append(img[0])
        titles.append(f"w={g}")
    safe = (p.replace(" ", "_") or "empty").replace('"', "")
    save_grid(imgs, titles, OUT / f"grid_{safe}.png")
print("prompt x guidance grids done")

# --- 5. Perf: repeat 50-step run 3x for timing stability ---
times = []
for _ in range(3):
    _, dt = generate("A handwritten digit 5", 5.0, 50, 422)
    times.append(round(dt, 2))
results.append({"prompt": "perf timing (3x)", "cfg": 5, "steps": 50, "seed": 422,
                "times_s": times})

(OUT / "validation_results.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results[-1]))
print("ALL DONE ->", OUT)
