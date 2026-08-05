from pathlib import Path
import math

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "experiment_1" / "scheduler_start_proof"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_TRAIN_TIMESTEPS = 1000
STEP_COUNTS = [1, 5, 10, 20, 50, 100, 200, 250, 300, 350, 500]


def diffusers_leading_timesteps(num_inference_steps, num_train_timesteps=1000):
    """Reproduce diffusers DDPMScheduler default leading timestep spacing."""
    step_ratio = num_train_timesteps // num_inference_steps
    timesteps = (np.arange(0, num_inference_steps) * step_ratio).round()[::-1].astype(np.int64)
    return timesteps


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
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr


def noisy_version(clean, timestep, rng):
    noise = rng.standard_normal(clean.shape).astype(np.float32)
    alpha_bar = ALPHAS_CUMPROD[timestep]
    x_t = math.sqrt(alpha_bar) * clean + math.sqrt(1 - alpha_bar) * noise
    x_t = (x_t - x_t.min()) / max(x_t.max() - x_t.min(), 1e-8)
    return x_t, alpha_bar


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
        "alpha_bar_at_first_t": alpha_bar,
        "signal_std_sqrt_alpha": math.sqrt(alpha_bar),
        "noise_std_sqrt_1_minus_alpha": math.sqrt(1 - alpha_bar),
    })

csv_path = OUTPUT_DIR / "ddpm_first_timestep_table.csv"
with csv_path.open("w") as f:
    f.write("inference_steps,first_timestep,alpha_bar_at_first_t,signal_std_sqrt_alpha,noise_std_sqrt_1_minus_alpha\n")
    for r in rows:
        f.write(
            f"{r['inference_steps']},{r['first_timestep']},"
            f"{r['alpha_bar_at_first_t']:.10f},"
            f"{r['signal_std_sqrt_alpha']:.10f},"
            f"{r['noise_std_sqrt_1_minus_alpha']:.10f}\n"
        )

print("DDPM default leading timestep spacing")
print("steps | first timestep | sqrt(alpha_bar) signal | sqrt(1-alpha_bar) noise")
for r in rows:
    print(
        f"{r['inference_steps']:>5} | {r['first_timestep']:>14} | "
        f"{r['signal_std_sqrt_alpha']:.4f} | {r['noise_std_sqrt_1_minus_alpha']:.4f}"
    )

clean = load_mnist_digit()
rng = np.random.default_rng(123)
pure_noise = rng.standard_normal(clean.shape).astype(np.float32)
pure_noise_display = (pure_noise - pure_noise.min()) / (pure_noise.max() - pure_noise.min())

comparison_steps = [250, 300, 350]
expected_images = []
for steps in comparison_steps:
    first_t = int(diffusers_leading_timesteps(steps)[0])
    img, alpha_bar = noisy_version(clean, first_t, rng)
    expected_images.append((steps, first_t, img, alpha_bar))

fig = plt.figure(figsize=(16, 8))
grid = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.05])

ax = fig.add_subplot(grid[0, :])
steps_x = [r["inference_steps"] for r in rows]
first_t_y = [r["first_timestep"] for r in rows]
ax.plot(steps_x, first_t_y, "o-", linewidth=2.5, color="#1f77b4")
for steps, first_t in zip(steps_x, first_t_y):
    if steps in {250, 300, 350, 500}:
        ax.annotate(f"{first_t}", (steps, first_t), textcoords="offset points", xytext=(0, 8), ha="center")
ax.axhline(999, color="black", linestyle="--", linewidth=1.2, alpha=0.6, label="pure-noise end of training schedule")
ax.set_title("Default DDPM Scheduler: First Timestep Is Not Monotonic in Requested Steps", fontweight="bold")
ax.set_xlabel("Requested inference steps")
ax.set_ylabel("First timestep used by scheduler")
ax.set_ylim(650, 1020)
ax.grid(True, alpha=0.25)
ax.legend(loc="lower left")

axes = [fig.add_subplot(grid[1, i]) for i in range(4)]
axes[0].imshow(pure_noise_display, cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Actual initialization\npure Gaussian noise", fontweight="bold")
axes[0].axis("off")

for ax_i, (steps, first_t, img, alpha_bar) in zip(axes[1:], expected_images):
    ax_i.imshow(img, cmap="gray", vmin=0, vmax=1)
    ax_i.set_title(
        f"Scheduler expectation\n{steps} steps starts at t={first_t}\n"
        f"signal sqrt(a)={math.sqrt(alpha_bar):.2f}",
        fontweight="bold",
        fontsize=10,
    )
    ax_i.axis("off")

fig.suptitle(
    "Proof of Mismatch: 350 Steps Starts at t=698 While We Still Feed Pure Noise",
    fontsize=15,
    fontweight="bold",
)
fig.tight_layout()

figure_path = OUTPUT_DIR / "ddpm_scheduler_start_mismatch_mnist.png"
fig.savefig(figure_path, dpi=220, bbox_inches="tight")
print(f"\nSaved figure: {figure_path}")
print(f"Saved table:  {csv_path}")


# A second figure makes the same point more visually: at t=698 the scheduler
# expects a partially signal-bearing MNIST-like x_t, not pure Gaussian noise.
fig2, axes2 = plt.subplots(3, 4, figsize=(15, 9))
for ax in axes2.ravel():
    ax.axis("off")

axes2[0, 0].imshow(clean, cmap="gray", vmin=0, vmax=1)
axes2[0, 0].set_title("Clean MNIST digit\n$x_0$", fontweight="bold")
axes2[1, 0].imshow(pure_noise_display, cmap="gray", vmin=0, vmax=1)
axes2[1, 0].set_title("Actual sampler input\npure Gaussian noise", fontweight="bold")
axes2[2, 0].text(
    0.5,
    0.5,
    "All runs initialize\nfrom pure noise,\nindependent of\nfirst timestep.",
    ha="center",
    va="center",
    fontsize=13,
)

for col, (steps, first_t, img, alpha_bar) in enumerate(expected_images, start=1):
    signal = math.sqrt(alpha_bar) * clean
    signal_display = signal / max(signal.max(), 1e-8)
    noise_std = math.sqrt(1 - alpha_bar)

    axes2[0, col].imshow(signal_display, cmap="gray", vmin=0, vmax=1)
    axes2[0, col].set_title(
        f"{steps} steps: first t={first_t}\nexpected signal weight={math.sqrt(alpha_bar):.2f}",
        fontweight="bold",
        fontsize=10,
    )

    axes2[1, col].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes2[1, col].set_title(
        f"Expected $x_t$\nnoise weight={noise_std:.2f}",
        fontsize=10,
    )

    mismatch = abs(1.0 - noise_std) + math.sqrt(alpha_bar)
    axes2[2, col].text(
        0.5,
        0.5,
        f"Scheduler assumes\nsignal + noise\n\n"
        f"sqrt(alpha)={math.sqrt(alpha_bar):.3f}\n"
        f"sqrt(1-alpha)={noise_std:.3f}\n\n"
        f"Mismatch vs pure noise\nis largest at 350.",
        ha="center",
        va="center",
        fontsize=11,
    )

fig2.suptitle(
    "MNIST Visual Proof: 350-Step Schedule Expects a Partially Denoised Sample",
    fontsize=15,
    fontweight="bold",
)
fig2.tight_layout()

figure_path2 = OUTPUT_DIR / "mnist_expected_noise_level_by_first_timestep.png"
fig2.savefig(figure_path2, dpi=220, bbox_inches="tight")
print(f"Saved MNIST visual proof: {figure_path2}")
