from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
OUTPUT = HERE / "ddpm_timestep_schedule_mismatch.pptx"

SLIDE_W = 13.333333
SLIDE_H = 7.5

BG = "07111F"
PANEL = "0D1B2E"
PANEL_2 = "12243A"
TEXT = "F4F7FB"
MUTED = "A9B7C9"
GRID = "2A3E55"
CYAN = "37C8FF"
AMBER = "FFBD59"
RED = "FF5F6D"
GREEN = "48D597"
WHITE = "FFFFFF"


def rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color)


def set_background(slide, color: str = BG) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(color)


def add_text(
    slide,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    size: float = 18,
    color: str = TEXT,
    bold: bool = False,
    font: str = "Aptos",
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    margin: float = 0.0,
    line_spacing: float | None = None,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    if line_spacing is not None:
        p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    return box


def add_rich_lines(slide, lines, x, y, w, h, *, margin=0.12, valign=MSO_ANCHOR.TOP):
    """Add one paragraph per line; each line is (text, size, color, bold, font)."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    tf.word_wrap = True
    for idx, (text, size, color, bold, font) in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(3)
        run = p.add_run()
        run.text = text
        run.font.name = font
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = rgb(color)
    return box


def add_card(slide, x, y, w, h, *, fill=PANEL, line=GRID, radius=True):
    shape_type = MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if radius else MSO_AUTO_SHAPE_TYPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.line.color.rgb = rgb(line)
    shape.line.width = Pt(1.2)
    return shape


def add_title(slide, title: str, subtitle: str, number: str) -> None:
    accent = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(0.45), Inches(0.34), Inches(0.08), Inches(0.73))
    accent.fill.solid()
    accent.fill.fore_color.rgb = rgb(CYAN)
    accent.line.fill.background()
    add_text(slide, title, 0.68, 0.28, 11.9, 0.52, size=26, bold=True, font="Aptos Display")
    add_text(slide, subtitle, 0.69, 0.82, 11.8, 0.34, size=12.5, color=MUTED)
    add_text(slide, number, 12.55, 0.35, 0.35, 0.3, size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def add_footer(slide, text: str) -> None:
    line = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(0.55), Inches(7.12), Inches(12.23), Inches(0.012))
    line.fill.solid()
    line.fill.fore_color.rgb = rgb(GRID)
    line.line.fill.background()
    add_text(slide, text, 0.56, 7.15, 12.15, 0.2, size=7.4, color="7F91A5")


def add_picture_fit(slide, path: Path, x: float, y: float, w: float, h: float):
    from PIL import Image

    with Image.open(path) as img:
        ratio = min(w / img.width, h / img.height)
        actual_w = img.width * ratio
        actual_h = img.height * ratio
    return slide.shapes.add_picture(
        str(path),
        Inches(x + (w - actual_w) / 2),
        Inches(y + (h - actual_h) / 2),
        width=Inches(actual_w),
        height=Inches(actual_h),
    )


def add_schedule_table(slide, x, y, w, h):
    rows, cols = 5, 5
    table = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h)).table
    widths = [0.52, 0.55, 0.72, 1.22, 1.37]
    for idx, width in enumerate(widths):
        table.columns[idx].width = Inches(width)
    headers = ["N", "step ratio", "first t", "expected signal power", "reading"]
    data = [
        ["250", "4", "996", "0.002%", "matched"],
        ["300", "3", "897", "2.51%", "degraded"],
        ["350", "2", "698", "20.4%", "collapse"],
        ["500", "2", "998", "0.0002%", "recovery predicted"],
    ]
    colors = [GREEN, AMBER, RED, GREEN]
    for c, header in enumerate(headers):
        cell = table.cell(0, c)
        cell.text = header
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(PANEL_2)
        cell.margin_left = cell.margin_right = Inches(0.035)
        cell.margin_top = cell.margin_bottom = Inches(0.02)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.runs[0]
        run.font.name = "Aptos"
        run.font.size = Pt(8.2)
        run.font.bold = True
        run.font.color.rgb = rgb(TEXT)
    for r_idx, row in enumerate(data, start=1):
        for c_idx, value in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.text = value
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(PANEL if r_idx % 2 else "102137")
            cell.margin_left = cell.margin_right = Inches(0.025)
            cell.margin_top = cell.margin_bottom = Inches(0.01)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            run = p.runs[0]
            run.font.name = "Aptos"
            run.font.size = Pt(8.7)
            run.font.bold = c_idx in (0, 2, 4)
            run.font.color.rgb = rgb(colors[r_idx - 1] if c_idx in (0, 2, 4) else TEXT)
    return table


def build_slide_1(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_title(
        slide,
        "The 350-step run never goes “past” the 250-step image",
        "Each sweep column restarts from pure noise; changing N rebuilds the full timestep grid.",
        "1 / 2",
    )

    add_card(slide, 0.55, 1.33, 4.7, 1.40)
    add_text(slide, "What the notebooks actually execute", 0.78, 1.50, 4.25, 0.28, size=12, color=CYAN, bold=True)
    code = (
        "latents = torch.randn(...)       # restart\n"
        "sched.set_timesteps(N)           # rebuild grid\n"
        "for t in sched.timesteps: ...    # ends at t = 0"
    )
    add_text(slide, code, 0.78, 1.84, 4.25, 0.70, size=10.5, color=TEXT, font="Consolas", line_spacing=1.0)

    add_card(slide, 0.55, 2.91, 4.7, 1.03, line=CYAN)
    add_text(slide, "Default Diffusers “leading” spacing", 0.78, 3.06, 4.25, 0.24, size=11.5, color=CYAN, bold=True)
    add_picture_fit(slide, ASSETS / "schedule_formula.png", 0.93, 3.30, 3.95, 0.39)
    add_text(slide, "Floor division makes the start timestep sawtooth—not monotonic.", 0.78, 3.70, 4.25, 0.18, size=8.4, color=MUTED, align=PP_ALIGN.CENTER)

    add_card(slide, 0.55, 4.12, 4.7, 2.70)
    add_text(slide, "Exact schedule values (T = 1000, cosine β)", 0.78, 4.28, 4.25, 0.25, size=11.5, color=TEXT, bold=True)
    add_schedule_table(slide, 0.78, 4.63, 4.25, 1.63)
    add_text(
        slide,
        "At N=350, the grid is 698, 696, …, 0. It skips all 301 levels t=999…699.",
        0.78,
        6.36,
        4.25,
        0.32,
        size=9.4,
        color=RED,
        bold=True,
        align=PP_ALIGN.CENTER,
    )

    add_card(slide, 5.52, 1.33, 7.26, 2.14)
    add_picture_fit(slide, ASSETS / "mnist_initial_condition_mismatch.png", 5.66, 1.47, 6.98, 1.86)

    add_card(slide, 5.52, 3.65, 7.26, 1.37, line=RED)
    add_text(slide, "Training distribution at each timestep", 5.78, 3.82, 3.55, 0.24, size=11.3, color=CYAN, bold=True)
    add_picture_fit(slide, ASSETS / "training_marginal_formula.png", 5.82, 4.08, 3.45, 0.48)
    add_rich_lines(
        slide,
        [
            ("At N=350, t=698 implies:", 11.3, TEXT, True, "Aptos"),
            ("x₆₉₈ = 0.452 x₀ + 0.892 ε", 17.5, RED, True, "Cambria Math"),
            ("But the sampler supplies ε: 0% signal.", 11.3, TEXT, True, "Aptos"),
        ],
        9.48,
        3.78,
        3.03,
        1.08,
        margin=0,
    )

    add_card(slide, 5.52, 5.20, 7.26, 1.62, fill="151E2D", line=RED)
    add_text(slide, "CAUSE", 5.78, 5.40, 0.75, 0.27, size=10, color=RED, bold=True, align=PP_ALIGN.CENTER)
    add_text(
        slide,
        "The first model query is off-distribution: pure noise is mislabeled as a partly structured sample.",
        6.68,
        5.35,
        5.72,
        0.55,
        size=15.5,
        color=TEXT,
        bold=True,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_text(
        slide,
        "The result is failed reverse sampling / persistent noise—not a valid DDPM chain continuing below t=0.",
        6.68,
        6.02,
        5.72,
        0.48,
        size=11.2,
        color=MUTED,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_footer(
        slide,
        "Sources: Exp. 1 scheduler proof notebook + raw MNIST digit; Exp. 3 generation helper; local Diffusers 0.35.2 DDPMScheduler.set_timesteps().",
    )


def build_slide_2(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_title(
        slide,
        "Experiment 3: collapse tracks the wrong start timestep",
        "Within each row: fixed prompt, guidance, and initial seed; 350 steps collapses across every tested style.",
        "2 / 2",
    )

    add_card(slide, 0.55, 1.33, 8.33, 5.62)
    add_picture_fit(slide, ASSETS / "wikiart_200_350_selected_grid.png", 0.68, 1.47, 8.07, 5.33)
    add_text(
        slide,
        "Observed across independent runs — not snapshots from one trajectory",
        1.02,
        6.68,
        7.38,
        0.18,
        size=8.6,
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )

    add_card(slide, 9.08, 1.33, 3.70, 2.42)
    add_picture_fit(slide, ASSETS / "schedule_start_vs_fid.png", 9.20, 1.47, 3.46, 2.14)

    add_card(slide, 9.08, 3.94, 3.70, 1.22, line=RED)
    add_text(slide, "WHY 350 FAILS", 9.32, 4.12, 1.34, 0.23, size=10, color=RED, bold=True)
    add_text(
        slide,
        "698, 696, …, 0 skips the high-noise phase where coarse structure should emerge.",
        9.32,
        4.40,
        3.20,
        0.54,
        size=12.2,
        color=TEXT,
        bold=True,
    )

    add_card(slide, 9.08, 5.35, 3.70, 1.60, fill="0B2530", line=GREEN)
    add_text(slide, "FIX + DECISIVE A/B", 9.32, 5.53, 1.70, 0.23, size=10, color=GREEN, bold=True)
    add_text(
        slide,
        "timestep_spacing = \"linspace\"\n(or a custom grid starting at 999)",
        9.32,
        5.83,
        3.18,
        0.48,
        size=11.2,
        color=TEXT,
        bold=True,
        font="Consolas",
    )
    add_text(
        slide,
        "Hold prompt, x_init, and scheduler RNG fixed. Recovery at N=350 isolates the mismatch.",
        9.32,
        6.36,
        3.18,
        0.40,
        size=9.2,
        color=MUTED,
    )

    add_footer(
        slide,
        "Sources: Exp. 3 multi-style sweep and FID notebook (32 real / 32 generated per N; corroborative). For LDM, replace x_t with latent z_t—the scheduler math is unchanged.",
    )


def build() -> Path:
    required = [
        ASSETS / "mnist_initial_condition_mismatch.png",
        ASSETS / "wikiart_200_350_selected_grid.png",
        ASSETS / "schedule_start_vs_fid.png",
        ASSETS / "schedule_formula.png",
        ASSETS / "training_marginal_formula.png",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Run build_assets.py first. Missing: " + ", ".join(missing))

    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    build_slide_1(prs)
    build_slide_2(prs)
    prs.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build())
