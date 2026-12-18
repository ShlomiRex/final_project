from pathlib import Path
import math

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_IMAGE = (
    PROJECT_ROOT
    / "research-paper"
    / "figures"
    / "experiments"
    / "experiment_3"
    / "inference_steps_sweep_multi_styles.png"
)
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "experiment_3" / "scheduler_start_proof"
PAPER_FIGURE_DIR = PROJECT_ROOT / "research-paper" / "figures" / "experiments" / "experiment_3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_TRAIN_TIMESTEPS = 1000
ORIGINAL_STEP_COUNTS = [1, 5, 10, 20, 50, 100, 200, 250, 300, 350]
EXTRA_STEP_COUNTS = [400, 450, 500]
STEP_COUNTS = ORIGINAL_STEP_COUNTS + EXTRA_STEP_COUNTS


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


betas = betas_for_alpha_bar(NUM_TRAIN_TIMESTEPS)
alphas_cumprod = np.cumprod(1.0 - betas)

rows = []
for steps in STEP_COUNTS:
    first_t = int(diffusers_leading_timesteps(steps, NUM_TRAIN_TIMESTEPS)[0])
    alpha_bar = float(alphas_cumprod[first_t])
    rows.append(
        {
            "steps": steps,
            "first_t": first_t,
            "signal": math.sqrt(alpha_bar),
            "noise": math.sqrt(1 - alpha_bar),
        }
    )

csv_path = OUTPUT_DIR / "wikiart_steps_scheduler_first_timestep_table.csv"
with csv_path.open("w") as f:
    f.write("inference_steps,first_timestep,signal_weight,noise_weight\n")
    for row in rows:
        f.write(f"{row['steps']},{row['first_t']},{row['signal']:.10f},{row['noise']:.10f}\n")

img = Image.open(SOURCE_IMAGE).convert("RGB")
w, h = img.size

# The source grid uses 10 evenly spaced columns across almost the full canvas.
col_w = w / len(ORIGINAL_STEP_COUNTS)
extended_w = w + col_w * len(EXTRA_STEP_COUNTS)
image_top = 95
image_bottom = h - 20

fig = plt.figure(figsize=(22, 15.2), dpi=180)
gs = fig.add_gridspec(2, 1, height_ratios=[6.5, 1.95], hspace=0.05)

ax_img = fig.add_subplot(gs[0, 0])
ax_img.imshow(img)
ax_img.set_xlim(0, extended_w)
ax_img.set_ylim(h, 0)
ax_img.set_axis_off()

row_by_steps = {row["steps"]: row for row in rows}

for col_idx, steps in enumerate(ORIGINAL_STEP_COUNTS):
    row = row_by_steps[steps]
    x = col_idx * col_w
    is_problem = row["steps"] in (300, 350)
    color = "#a66a00" if row["steps"] == 300 else "#b00020" if row["steps"] == 350 else "#202020"
    label_y = image_top - 10 if not is_problem else image_top - 38
    ax_img.text(
        x + col_w / 2,
        label_y,
        f"start t={row['first_t']}",
        ha="center",
        va="bottom",
        color=color,
        fontsize=10 if not is_problem else 12,
        fontweight="bold" if is_problem else "normal",
        bbox=dict(
            facecolor="white",
            edgecolor=color if is_problem else "none",
            boxstyle="round,pad=0.16",
            alpha=0.92,
            linewidth=1.4,
        ),
    )

for steps, color in [(300, "#ffb000"), (350, "#d62728")]:
    col_idx = ORIGINAL_STEP_COUNTS.index(steps)
    x = col_idx * col_w
    rect = patches.Rectangle(
        (x + 5, image_top),
        col_w - 10,
        image_bottom - image_top,
        linewidth=7,
        edgecolor=color,
        facecolor=color,
        alpha=0.16,
    )
    ax_img.add_patch(rect)

extra_row_h = (image_bottom - image_top) / 6
for extra_idx, steps in enumerate(EXTRA_STEP_COUNTS):
    row = row_by_steps[steps]
    x = w + extra_idx * col_w
    color = "#b00020" if row["first_t"] < 900 else "#202020"
    ax_img.add_patch(
        patches.Rectangle(
            (x + 5, image_top),
            col_w - 10,
            image_bottom - image_top,
            linewidth=2,
            edgecolor="#9a9a9a",
            facecolor="#eef2f6",
            alpha=1.0,
        )
    )
    for r in range(6):
        y = image_top + r * extra_row_h
        signal_shade = max(0.0, min(1.0, row["signal"]))
        face_color = (
            0.90 + 0.08 * (1 - signal_shade),
            0.93 + 0.04 * (1 - signal_shade),
            0.97,
        )
        ax_img.add_patch(
            patches.Rectangle(
                (x + 15, y + 8),
                col_w - 30,
                extra_row_h - 16,
                linewidth=1,
                edgecolor="#c8c8c8",
                facecolor=face_color,
            )
        )
        gauge_x0 = x + 35
        gauge_x1 = x + col_w - 35
        gauge_y = y + extra_row_h * 0.52
        marker_x = gauge_x0 + (gauge_x1 - gauge_x0) * (row["first_t"] / (NUM_TRAIN_TIMESTEPS - 1))
        ax_img.plot([gauge_x0, gauge_x1], [gauge_y, gauge_y], color="#666666", linewidth=2)
        ax_img.scatter([marker_x], [gauge_y], s=34, color=color, zorder=5)
        ax_img.text(
            x + col_w / 2,
            y + extra_row_h * 0.30,
            f"signal {row['signal']:.2f}\nnoise {row['noise']:.2f}",
            ha="center",
            va="center",
            color="#4a4a4a",
            fontsize=8.5,
            fontweight="bold",
            linespacing=0.95,
        )
    ax_img.text(
        x + col_w / 2,
        image_top - 38,
        f"start t={row['first_t']}",
        ha="center",
        va="bottom",
        color=color,
        fontsize=12,
        fontweight="bold",
        bbox=dict(
            facecolor="white",
            edgecolor=color,
            boxstyle="round,pad=0.16",
            alpha=0.95,
            linewidth=1.4,
        ),
    )
    ax_img.text(
        x + col_w / 2,
        image_top - 2,
        f"{steps} steps",
        ha="center",
        va="bottom",
        color="#202020",
        fontsize=10,
        fontweight="bold",
    )
    ax_img.text(
        x + col_w / 2,
        (image_top + image_bottom) / 2,
        "scheduler-only\nextension",
        ha="center",
        va="center",
        color="#333333",
        fontsize=11,
        fontweight="bold",
        linespacing=1.15,
        bbox=dict(facecolor="white", edgecolor="#888888", boxstyle="round,pad=0.22", alpha=0.9),
    )

ax_proof = fig.add_subplot(gs[1, 0])
ax_proof.set_axis_off()
ax_proof.set_xlim(0, 1)
ax_proof.set_ylim(0, 1)

ax_proof.text(
    0.02,
    0.86,
    "Scheduler proof: inference always starts from pure noise, so the first timestep should be near t=999.",
    fontsize=18,
    fontweight="bold",
    ha="left",
)
ax_proof.text(
    0.02,
    0.72,
    "But default DDPM timestep spacing is not monotonic in the requested step count: 300, 350, 400 and 450 start much lower.",
    fontsize=15,
    ha="left",
)

table_steps = [100, 200, 250, 300, 350, 400, 450, 500]
table_rows = [r for r in rows if r["steps"] in table_steps]
headers = ["Inference steps", "First scheduler t", "Expected signal", "Expected noise", "Interpretation"]
cell_text = []
for r in table_rows:
    if r["steps"] == 300:
        interp = "lower than expected"
    elif r["steps"] == 350:
        interp = "mismatch: expects partial image"
    elif r["steps"] in (400, 450):
        interp = "also starts too low"
    else:
        interp = "near pure-noise end"
    cell_text.append(
        [
            str(r["steps"]),
            str(r["first_t"]),
            f"{r['signal']:.2f}",
            f"{r['noise']:.2f}",
            interp,
        ]
    )

table = ax_proof.table(
    cellText=cell_text,
    colLabels=headers,
    loc="lower left",
    cellLoc="center",
    colLoc="center",
    bbox=[0.02, 0.05, 0.96, 0.56],
    colWidths=[0.16, 0.16, 0.14, 0.14, 0.36],
)
table.auto_set_font_size(False)
table.set_fontsize(12)

for (row, col), cell in table.get_celld().items():
    cell.set_linewidth(1.2)
    if row == 0:
        cell.set_facecolor("#202020")
        cell.set_text_props(color="white", weight="bold")
    elif cell_text[row - 1][0] == "350":
        cell.set_facecolor("#ffe5e5")
        if col in (0, 1, 2, 4):
            cell.set_text_props(weight="bold", color="#b00020")
    elif cell_text[row - 1][0] == "300":
        cell.set_facecolor("#fff3cf")
        if col in (0, 1, 4):
            cell.set_text_props(weight="bold", color="#a66a00")
    elif cell_text[row - 1][0] in ("400", "450"):
        cell.set_facecolor("#fff8dd")
        if col in (0, 1, 4):
            cell.set_text_props(weight="bold", color="#8a5a00")
    else:
        cell.set_facecolor("#f7f7f7")

fig.suptitle(
    "WikiArt Step Sweep + DDPM Scheduler Mismatch",
    fontsize=24,
    fontweight="bold",
    y=0.99,
)

output_path = OUTPUT_DIR / "wikiart_inference_steps_sweep_with_scheduler_proof.png"
paper_path = PAPER_FIGURE_DIR / "inference_steps_sweep_multi_styles_scheduler_proof.png"
fig.savefig(output_path, bbox_inches="tight", facecolor="white")
fig.savefig(paper_path, bbox_inches="tight", facecolor="white")

print("Saved annotated figure:")
print(output_path)
print(paper_path)
print("\nScheduler table:")
for row in rows:
    print(
        f"{row['steps']:>3} steps -> first t={row['first_t']:>3}, "
        f"signal={row['signal']:.2f}, noise={row['noise']:.2f}"
    )
print(f"\nSaved CSV: {csv_path}")
