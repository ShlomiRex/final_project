from pathlib import Path
import math

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "experiment_1" / "scheduler_start_proof"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_TRAIN_TIMESTEPS = 1000
STEP_COUNTS = [1, 2, 5, 10, 20, 25, 50]
VISUAL_STEP_COUNTS = [1, 2, 5, 10, 20, 50]


def diffusers_leading_timesteps(num_inference_steps, num_train_timesteps=1000):
    """Reproduce diffusers DDPMScheduler default leading timestep spacing."""
    step_ratio = num_train_timesteps // num_inference_steps
    return (np.arange(0, num_inference_steps) * step_ratio).round()[::-1].astype(np.int64)


def betas_for_alpha_bar(num_diffusion_timesteps, max_beta=0.999):
    """Reproduce diffusers squaredcos_cap_v2 beta schedule."""
    def alpha_bar(time_step):
        return math.cos((time_step + 0.008) / 1.008 * math.pi / 2) ** 2

    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas, dtype=np.float64)


def load_mnist_digit():
    img_path = PROJECT_ROOT / "outputs" / "experiment_1" / "dataset" / "digit_7" / "0011.png"
    img = Image.open(img_path).convert("L").resize((28, 28), Image.Resampling.NEAREST)
    return np.asarray(img, dtype=np.float32) / 255.0


def display_noise(noise):
    return (noise - noise.min()) / max(noise.max() - noise.min(), 1e-8)


def noisy_version(clean, timestep, rng):
    noise = rng.standard_normal(clean.shape).astype(np.float32)
    alpha_bar = ALPHAS_CUMPROD[timestep]
    x_t = math.sqrt(alpha_bar) * clean + math.sqrt(1 - alpha_bar) * noise
    return display_noise(x_t), alpha_bar


BETAS = betas_for_alpha_bar(NUM_TRAIN_TIMESTEPS)
ALPHAS_CUMPROD = np.cumprod(1.0 - BETAS)

rows = []
for steps in STEP_COUNTS:
    timesteps = diffusers_leading_timesteps(steps, NUM_TRAIN_TIMESTEPS)
    first_t = int(timesteps[0])
    alpha_bar = float(ALPHAS_CUMPROD[first_t])
    rows.append({
        "inference_steps": steps,
        "first_timestep": first_t,
        "signal_weight_sqrt_alpha": math.sqrt(alpha_bar),
        "noise_weight_sqrt_1_minus_alpha": math.sqrt(1 - alpha_bar),
    })

csv_path = OUTPUT_DIR / "mnist_low_step_first_timestep_table.csv"
with csv_path.open("w") as f:
    f.write("inference_steps,first_timestep,signal_weight_sqrt_alpha,noise_weight_sqrt_1_minus_alpha\n")
    for r in rows:
        f.write(
            f"{r['inference_steps']},{r['first_timestep']},"
            f"{r['signal_weight_sqrt_alpha']:.10f},"
            f"{r['noise_weight_sqrt_1_minus_alpha']:.10f}\n"
        )

print("MNIST low-step DDPM scheduler proof")
print("steps | first timestep | expected signal weight | expected noise weight")
for r in rows:
    print(
        f"{r['inference_steps']:>5} | {r['first_timestep']:>14} | "
        f"{r['signal_weight_sqrt_alpha']:.4f} | {r['noise_weight_sqrt_1_minus_alpha']:.4f}"
    )

clean = load_mnist_digit()
rng = np.random.default_rng(123)
pure_noise = display_noise(rng.standard_normal(clean.shape).astype(np.float32))

fig = plt.figure(figsize=(16, 8))
grid = fig.add_gridspec(2, 1, height_ratios=[0.85, 1.15])

ax = fig.add_subplot(grid[0, 0])
steps_x = [r["inference_steps"] for r in rows]
first_t_y = [r["first_timestep"] for r in rows]
ax.plot(steps_x, first_t_y, "o-", linewidth=2.5, color="#1f77b4")
for steps, first_t in zip(steps_x, first_t_y):
    ax.annotate(f"{first_t}", (steps, first_t), textcoords="offset points", xytext=(0, 8), ha="center")
ax.axhline(999, color="black", linestyle="--", linewidth=1.2, alpha=0.6, label="pure-noise end of training schedule")
ax.set_title("MNIST DDPM: Low Inference Steps Start Too Far From the Pure-Noise End", fontweight="bold")
ax.set_xlabel("Requested inference steps")
ax.set_ylabel("First timestep used by scheduler")
ax.set_ylim(-40, 1040)
ax.grid(True, alpha=0.25)
ax.legend(loc="lower right")

sub = grid[1, 0].subgridspec(2, len(VISUAL_STEP_COUNTS) + 1)
axes = np.array([[fig.add_subplot(sub[r, c]) for c in range(len(VISUAL_STEP_COUNTS) + 1)] for r in range(2)])
for a in axes.ravel():
    a.axis("off")

axes[0, 0].imshow(clean, cmap="gray", vmin=0, vmax=1)
axes[0, 0].set_title("Clean MNIST\n$x_0$", fontweight="bold")
axes[1, 0].imshow(pure_noise, cmap="gray", vmin=0, vmax=1)
axes[1, 0].set_title("Actual input\npure noise", fontweight="bold")

for col, steps in enumerate(VISUAL_STEP_COUNTS, start=1):
    first_t = int(diffusers_leading_timesteps(steps)[0])
    expected_img, alpha_bar = noisy_version(clean, first_t, rng)
    signal_weight = math.sqrt(alpha_bar)
    noise_weight = math.sqrt(1 - alpha_bar)

    axes[0, col].imshow(expected_img, cmap="gray", vmin=0, vmax=1)
    axes[0, col].set_title(
        f"{steps} step{'s' if steps > 1 else ''}\nfirst t={first_t}",
        fontweight="bold",
        fontsize=10,
    )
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
    )

fig.suptitle(
    "MNIST Proof: Very Low Step Counts Give the Model the Wrong Starting Noise Level",
    fontsize=15,
    fontweight="bold",
)
fig.tight_layout()

figure_path = OUTPUT_DIR / "mnist_low_step_scheduler_mismatch.png"
fig.savefig(figure_path, dpi=220, bbox_inches="tight")
print(f"\nSaved figure: {figure_path}")
print(f"Saved table:  {csv_path}")
