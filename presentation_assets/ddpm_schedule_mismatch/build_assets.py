from __future__ import annotations

import math
import struct
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ASSET_DIR = HERE / "assets"
ASSET_DIR.mkdir(parents=True, exist_ok=True)

BG = "#07111f"
PANEL = "#0d1b2e"
TEXT = "#f4f7fb"
MUTED = "#a9b7c9"
CYAN = "#37c8ff"
AMBER = "#ffbd59"
RED = "#ff5f6d"
GREEN = "#48d597"

NUM_TRAIN_TIMESTEPS = 1000


def betas_for_alpha_bar(num_diffusion_timesteps: int, max_beta: float = 0.999) -> np.ndarray:
    """Match the squaredcos_cap_v2 schedule used by the project."""

    def alpha_bar(time_step: float) -> float:
        return math.cos((time_step + 0.008) / 1.008 * math.pi / 2) ** 2

    betas: list[float] = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.asarray(betas, dtype=np.float64)


ALPHAS_CUMPROD = np.cumprod(1.0 - betas_for_alpha_bar(NUM_TRAIN_TIMESTEPS))


def leading_start_timestep(num_inference_steps: int) -> int:
    step_ratio = NUM_TRAIN_TIMESTEPS // num_inference_steps
    return (num_inference_steps - 1) * step_ratio


def _show_noise(ax, array: np.ndarray) -> None:
    # One common display range preserves the actual signal/noise comparison.
    ax.imshow(array, cmap="gray", vmin=-2.5, vmax=2.5, interpolation="nearest")
    ax.set_axis_off()


def make_mnist_initial_condition_figure() -> Path:
    digit_path = ROOT / "outputs" / "experiment_1" / "dataset" / "digit_7" / "0011.png"
    clean_01 = np.asarray(Image.open(digit_path).convert("L"), dtype=np.float32) / 255.0
    clean = clean_01 * 2.0 - 1.0
    eps = np.random.default_rng(7).standard_normal(clean.shape).astype(np.float32)

    t_250 = leading_start_timestep(250)
    t_350 = leading_start_timestep(350)
    x_250 = math.sqrt(float(ALPHAS_CUMPROD[t_250])) * clean + math.sqrt(
        1.0 - float(ALPHAS_CUMPROD[t_250])
    ) * eps
    x_350 = math.sqrt(float(ALPHAS_CUMPROD[t_350])) * clean + math.sqrt(
        1.0 - float(ALPHAS_CUMPROD[t_350])
    ) * eps

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.45), facecolor=BG)
    for ax in axes:
        ax.set_facecolor(PANEL)

    axes[0].imshow(clean_01, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_axis_off()
    axes[0].set_title("Experiment 1\nclean $x_0$", color=TEXT, fontsize=12, fontweight="bold", pad=9)

    _show_noise(axes[1], eps)
    axes[1].set_title(
        "Actual sampler input\n$\\epsilon \\sim \\mathcal{N}(0,I)$",
        color=CYAN,
        fontsize=12,
        fontweight="bold",
        pad=9,
    )

    _show_noise(axes[2], x_250)
    axes[2].set_title(
        "$N=250$: expects $t=996$\nsignal power $\\approx 0.002\\%$",
        color=GREEN,
        fontsize=12,
        fontweight="bold",
        pad=9,
    )

    _show_noise(axes[3], x_350)
    axes[3].set_title(
        "$N=350$: expects $t=698$\nsignal power $=20.4\\%$",
        color=RED,
        fontsize=12,
        fontweight="bold",
        pad=9,
    )

    fig.text(
        0.75,
        0.005,
        "Mismatch: the model is told to expect the right-hand distribution, but receives pure noise.",
        color=RED,
        fontsize=12,
        fontweight="bold",
        ha="center",
    )
    fig.subplots_adjust(left=0.015, right=0.995, top=0.78, bottom=0.14, wspace=0.12)
    out = ASSET_DIR / "mnist_initial_condition_mismatch.png"
    fig.savefig(out, dpi=220, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return out


def _resample_filter() -> int:
    return getattr(Image.Resampling, "LANCZOS", Image.LANCZOS)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _grid_geometry(img: Image.Image) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return robust column/row crop ranges for the saved 10x6 matplotlib grid."""
    width, height = img.size
    # The saved figure has a ~91 px title band and almost equally spaced axes.
    col_pitch = width / 10.0
    image_top = int(round(height * 0.052))
    row_pitch = (height - image_top) / 6.0
    columns: list[tuple[int, int]] = []
    rows: list[tuple[int, int]] = []
    for col in range(10):
        left = int(round(col * col_pitch + col_pitch * 0.025))
        right = int(round((col + 1) * col_pitch - col_pitch * 0.025))
        columns.append((left, right))
    for row in range(6):
        top = int(round(image_top + row * row_pitch + row_pitch * 0.035))
        bottom = int(round(image_top + (row + 1) * row_pitch - row_pitch * 0.035))
        rows.append((top, bottom))
    return columns, rows


def make_wikiart_selected_grid() -> Path:
    source = (
        ROOT
        / "research-paper"
        / "figures"
        / "experiments"
        / "experiment_3"
        / "inference_steps_sweep_multi_styles.png"
    )
    img = Image.open(source).convert("RGB")
    columns, rows = _grid_geometry(img)

    selected_columns = [(6, "200", 995, GREEN), (7, "250", 996, GREEN), (8, "300", 897, AMBER), (9, "350", 698, RED)]
    selected_rows = [(0, "Impressionism"), (2, "Baroque"), (5, "Ukiyo-e")]

    cell_w, cell_h = 390, 330
    left_label = 190
    header_h = 112
    gap = 12
    canvas_w = left_label + 4 * cell_w + 3 * gap
    canvas_h = header_h + 3 * cell_h + 2 * gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
    draw = ImageDraw.Draw(canvas)
    title_font = _font(32, bold=True)
    small_font = _font(23, bold=False)
    row_font = _font(27, bold=True)

    for out_col, (source_col, steps, start_t, color) in enumerate(selected_columns):
        x = left_label + out_col * (cell_w + gap)
        draw.text((x + cell_w / 2, 8), f"{steps} steps", font=title_font, fill=color, anchor="ma")
        draw.text((x + cell_w / 2, 55), f"first t = {start_t}", font=small_font, fill=TEXT, anchor="ma")

    for out_row, (source_row, style) in enumerate(selected_rows):
        y = header_h + out_row * (cell_h + gap)
        draw.text((left_label - 18, y + cell_h / 2), style, font=row_font, fill=TEXT, anchor="rm")
        for out_col, (source_col, _steps, _start_t, color) in enumerate(selected_columns):
            left, right = columns[source_col]
            top, bottom = rows[source_row]
            crop = img.crop((left, top, right, bottom)).resize((cell_w, cell_h), _resample_filter())
            x = left_label + out_col * (cell_w + gap)
            canvas.paste(crop, (x, y))
            border_w = 7 if source_col in (8, 9) else 3
            draw.rectangle((x, y, x + cell_w - 1, y + cell_h - 1), outline=color, width=border_w)

    out = ASSET_DIR / "wikiart_200_350_selected_grid.png"
    canvas.save(out, quality=95)
    return out


def make_schedule_metric_chart() -> Path:
    steps = np.asarray([250, 300, 350], dtype=float)
    start_t = np.asarray([996, 897, 698], dtype=float)
    fid = np.asarray([274.43, 316.25, 486.88], dtype=float)

    fig, ax = plt.subplots(figsize=(6.0, 3.6), facecolor=BG)
    ax.set_facecolor(PANEL)
    ax2 = ax.twinx()

    ax.plot(steps, start_t, "o-", color=CYAN, linewidth=3, markersize=8, label="first scheduler $t$")
    ax.axhline(999, color=MUTED, linewidth=1.4, linestyle="--")
    ax2.plot(steps, fid, "s-", color=RED, linewidth=3, markersize=8, label="FID (lower is better)")

    for x, y in zip(steps, start_t):
        ax.annotate(f"{int(y)}", (x, y), xytext=(0, 9), textcoords="offset points", color=CYAN, ha="center", fontsize=11, fontweight="bold")
    for x, y in zip(steps, fid):
        ax2.annotate(f"{y:.0f}", (x, y), xytext=(0, -17), textcoords="offset points", color=RED, ha="center", fontsize=11, fontweight="bold")

    ax.set_xlim(238, 362)
    ax.set_ylim(640, 1030)
    ax2.set_ylim(240, 525)
    ax.set_xticks(steps)
    ax.set_xlabel("requested inference steps $N$", color=TEXT, fontsize=11)
    ax.set_ylabel("first timestep", color=CYAN, fontsize=11)
    ax2.set_ylabel("small-batch FID", color=RED, fontsize=11)
    ax.tick_params(axis="x", colors=TEXT)
    ax.tick_params(axis="y", colors=CYAN)
    ax2.tick_params(axis="y", colors=RED)
    for spine in ax.spines.values():
        spine.set_color("#52657a")
    for spine in ax2.spines.values():
        spine.set_color("#52657a")
    ax.grid(True, alpha=0.15, color="white")
    ax.set_title("As the schedule starts lower, quality collapses", color=TEXT, fontsize=13, fontweight="bold", pad=10)

    handles = [ax.lines[0], ax2.lines[0]]
    labels = ["first scheduler $t$", "FID $\\downarrow$"]
    legend = ax.legend(handles, labels, loc="lower left", frameon=False, fontsize=10)
    for text in legend.get_texts():
        text.set_color(TEXT)

    fig.tight_layout()
    out = ASSET_DIR / "schedule_start_vs_fid.png"
    fig.savefig(out, dpi=220, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return out


def make_formula_images() -> list[Path]:
    formulas = [
        (
            "schedule_formula.png",
            r"$t_{\mathrm{start}}(N)=(N-1)\left\lfloor\frac{1000}{N}\right\rfloor$",
            28,
        ),
        (
            "training_marginal_formula.png",
            r"$x_t=\sqrt{\bar{\alpha}_t}\,x_0+\sqrt{1-\bar{\alpha}_t}\,\epsilon$",
            27,
        ),
    ]
    outputs: list[Path] = []
    for filename, formula, size in formulas:
        fig = plt.figure(figsize=(7.2, 0.82), facecolor="none")
        fig.text(0.5, 0.5, formula, color=TEXT, fontsize=size, fontweight="bold", ha="center", va="center")
        out = ASSET_DIR / filename
        fig.savefig(out, dpi=220, transparent=True, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        outputs.append(out)
    return outputs


def write_schedule_csv() -> Path:
    rows = [250, 300, 350, 500]
    out = ASSET_DIR / "schedule_values.csv"
    lines = ["inference_steps,step_ratio,first_timestep,signal_coefficient,signal_power,noise_coefficient"]
    for n in rows:
        t = leading_start_timestep(n)
        alpha_bar = float(ALPHAS_CUMPROD[t])
        lines.append(
            f"{n},{NUM_TRAIN_TIMESTEPS // n},{t},{math.sqrt(alpha_bar):.8f},{alpha_bar:.8f},{math.sqrt(1-alpha_bar):.8f}"
        )
    out.write_text("\n".join(lines) + "\n")
    return out


def main() -> None:
    paths = [
        make_mnist_initial_condition_figure(),
        make_wikiart_selected_grid(),
        make_schedule_metric_chart(),
        write_schedule_csv(),
    ]
    paths.extend(make_formula_images())
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
