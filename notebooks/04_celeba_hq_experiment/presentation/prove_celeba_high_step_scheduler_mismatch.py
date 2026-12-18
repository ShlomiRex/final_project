from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "experiment_4" / "scheduler_start_proof"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_FIGURE = (
    PROJECT_ROOT
    / "research-paper"
    / "figures"
    / "experiments"
    / "experiment_4"
    / "inference_by_gender_and_hair_color.png"
)

NUM_TRAIN_TIMESTEPS = 1000
STEP_COUNTS = [50, 100, 200, 250, 300, 350, 500]
VISUAL_STEP_COUNTS = [100, 200, 250, 300, 350, 500]


def diffusers_leading_timesteps(num_inference_steps, num_train_timesteps=1000):
    """Reproduce diffusers DDPMScheduler default leading timestep spacing."""
    step_ratio = num_train_timesteps // num_inference_steps
    return (np.arange(0, num_inference_steps) * step_ratio).round()[::-1].astype(np.int64)


def betas_for_alpha_bar(num_diffusion_timesteps, max_beta=0.999):
    """Reproduce diffusers squaredcos_cap_v2 beta schedule used in Exp4."""

    def alpha_bar(time_step):
        return math.cos((time_step + 0.008) / 1.008 * math.pi / 2) ** 2

    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas, dtype=np.float64)


def load_face_proxy():
    """Crop one generated CelebA-HQ-style face from the Exp4 paper figure."""
    img = Image.open(SOURCE_FIGURE).convert("RGB")
    # Top-left generated sample in the gender x hair-color grid.
    face = img.crop((10, 127, 292, 409)).resize((256, 256), Image.Resampling.LANCZOS)
    return np.asarray(face, dtype=np.float32) / 255.0


def display_image(x):
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / max(hi - lo, 1e-8)


def noisy_version(clean, timestep, rng):
    noise = rng.standard_normal(clean.shape).astype(np.float32)
    alpha_bar = float(ALPHAS_CUMPROD[timestep])
    x_t = math.sqrt(alpha_bar) * clean + math.sqrt(1 - alpha_bar) * noise
    return display_image(x_t), alpha_bar


BETAS = betas_for_alpha_bar(NUM_TRAIN_TIMESTEPS)
ALPHAS_CUMPROD = np.cumprod(1.0 - BETAS)

rows = []
for steps in STEP_COUNTS:
    timesteps = diffusers_leading_timesteps(steps, NUM_TRAIN_TIMESTEPS)
    first_t = int(timesteps[0])
    alpha_bar = float(ALPHAS_CUMPROD[first_t])
    rows.append(
        {
            "inference_steps": steps,
            "first_timestep": first_t,
            "signal_weight_sqrt_alpha": math.sqrt(alpha_bar),
            "noise_weight_sqrt_1_minus_alpha": math.sqrt(1 - alpha_bar),
        }
    )

csv_path = OUTPUT_DIR / "celeba_high_step_first_timestep_table.csv"
with csv_path.open("w") as f:
    f.write("inference_steps,first_timestep,signal_weight_sqrt_alpha,noise_weight_sqrt_1_minus_alpha\n")
    for r in rows:
        f.write(
            f"{r['inference_steps']},{r['first_timestep']},"
            f"{r['signal_weight_sqrt_alpha']:.10f},"
            f"{r['noise_weight_sqrt_1_minus_alpha']:.10f}\n"
        )

print("CelebA-HQ Exp4 DDPM scheduler proof")
print("steps | first timestep | expected signal weight | expected noise weight")
for r in rows:
    print(
        f"{r['inference_steps']:>5} | {r['first_timestep']:>14} | "
        f"{r['signal_weight_sqrt_alpha']:.4f} | {r['noise_weight_sqrt_1_minus_alpha']:.4f}"
    )

clean = load_face_proxy()
rng = np.random.default_rng(123)
pure_noise = display_image(rng.standard_normal(clean.shape).astype(np.float32))

fig = plt.figure(figsize=(17, 8.6))
grid = fig.add_gridspec(2, 1, height_ratios=[0.9, 1.1], hspace=0.35)

ax = fig.add_subplot(grid[0, 0])
steps_x = [r["inference_steps"] for r in rows]
first_t_y = [r["first_timestep"] for r in rows]
ax.plot(steps_x, first_t_y, "o-", linewidth=2.5, color="#1f77b4")
for r in rows:
    ax.annotate(
        f"t={r['first_timestep']}",
        (r["inference_steps"], r["first_timestep"]),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
        fontsize=9,
    )
ax.axhline(999, color="black", linestyle="--", linewidth=1.2, alpha=0.65, label="pure-noise end of training schedule")
ax.fill_between([275, 375], 0, 920, color="#d62728", alpha=0.08, label="problematic region: 300-350 steps")
ax.set_title("CelebA-HQ Exp4: Some High Step Counts Start Too Low in the DDPM Schedule", fontweight="bold")
ax.set_xlabel("Requested inference steps")
ax.set_ylabel("First timestep used by scheduler")
ax.set_ylim(-40, 1040)
ax.set_xlim(35, 515)
ax.grid(True, alpha=0.25)
ax.legend(loc="lower left")

sub = grid[1, 0].subgridspec(2, len(VISUAL_STEP_COUNTS) + 1, wspace=0.12, hspace=0.15)
axes = np.array([[fig.add_subplot(sub[r, c]) for c in range(len(VISUAL_STEP_COUNTS) + 1)] for r in range(2)])
for a in axes.ravel():
    a.axis("off")

axes[0, 0].imshow(clean)
axes[0, 0].set_title("Face proxy\n$x_0$", fontweight="bold", fontsize=10)
axes[1, 0].imshow(pure_noise)
axes[1, 0].set_title("Actual sampler input\npure latent noise", fontweight="bold", fontsize=10)

for col, steps in enumerate(VISUAL_STEP_COUNTS, start=1):
    first_t = int(diffusers_leading_timesteps(steps)[0])
    expected_img, alpha_bar = noisy_version(clean, first_t, rng)
    signal_weight = math.sqrt(alpha_bar)
    noise_weight = math.sqrt(1 - alpha_bar)

    axes[0, col].imshow(expected_img)
    axes[0, col].set_title(
        f"{steps} steps\nfirst t={first_t}",
        fontweight="bold",
        fontsize=10,
    )
    color = "#b00020" if steps in (300, 350) else "#222222"
    axes[1, col].text(
        0.5,
        0.5,
        f"Scheduler expects:\n"
        f"signal={signal_weight:.2f}\n"
        f"noise={noise_weight:.2f}\n\n"
        f"Sampler gives:\n"
        f"pure noise",
        ha="center",
        va="center",
        fontsize=10,
        color=color,
        fontweight="bold" if steps in (300, 350) else "normal",
    )

fig.suptitle(
    "Proof of the Exp4 Step-Count Artifact: 300/350 Steps Are a Timestep-Spacing Mismatch",
    fontsize=15,
    fontweight="bold",
)

figure_path = OUTPUT_DIR / "celeba_high_step_scheduler_mismatch.png"
fig.savefig(figure_path, dpi=220, bbox_inches="tight", facecolor="white")
print(f"\nSaved figure: {figure_path}")
print(f"Saved table:  {csv_path}")
