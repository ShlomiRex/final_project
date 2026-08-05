from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import html
import shutil


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "presentation_assets" / "generated_deck"
PPTX_PATH = OUT_DIR / "text_to_image_diffusion_project.pptx"

SLIDE_W = 13_333_333
SLIDE_H = 7_500_000


def emu(inches):
    return int(inches * 914400)


def xesc(text):
    return html.escape(text, quote=True)


def image_size(path):
    data = path.read_bytes()
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data[:2] == b"\xff\xd8":
        i = 2
        while i < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            i += 2
            if marker in (0xD8, 0xD9):
                continue
            length = int.from_bytes(data[i:i + 2], "big")
            if marker in range(0xC0, 0xC4):
                h = int.from_bytes(data[i + 3:i + 5], "big")
                w = int.from_bytes(data[i + 5:i + 7], "big")
                return w, h
            i += length
    return 1600, 900


def media_type(path):
    suffix = path.suffix.lower()
    if suffix == ".png":
        return "image/png", "png"
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg", "jpeg"
    raise ValueError(f"Unsupported image type: {path}")


def title_shape(idx, text):
    return text_shape(idx, text, emu(0.55), emu(0.35), emu(12.2), emu(1.0), 28, bold=True)


def text_shape(idx, text, x, y, w, h, size=20, bold=False, color="111827", align="l"):
    b = ' b="1"' if bold else ""
    return f"""
      <p:sp>
        <p:nvSpPr><p:cNvPr id="{idx}" name="TextBox {idx}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
        <p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr>
        <p:txBody>
          <a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0"/>
          <a:lstStyle/>
          <a:p><a:pPr algn="{align}"/><a:r><a:rPr lang="en-US" sz="{size * 100}"{b}><a:solidFill><a:srgbClr val="{color}"/></a:solidFill></a:rPr><a:t>{xesc(text)}</a:t></a:r></a:p>
        </p:txBody>
      </p:sp>"""


def bullets_shape(idx, bullets, x, y, w, h, size=18):
    parts = []
    for bullet in bullets:
        parts.append(
            f"""<a:p>
              <a:pPr marL="285750" indent="-171450"><a:buFont typeface="Arial"/><a:buChar char="•"/></a:pPr>
              <a:r><a:rPr lang="en-US" sz="{size * 100}"><a:solidFill><a:srgbClr val="1F2937"/></a:solidFill></a:rPr><a:t>{xesc(bullet)}</a:t></a:r>
            </a:p>"""
        )
    body = "\n".join(parts)
    return f"""
      <p:sp>
        <p:nvSpPr><p:cNvPr id="{idx}" name="Bullets {idx}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
        <p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr>
        <p:txBody><a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0"/><a:lstStyle/>{body}</p:txBody>
      </p:sp>"""


def formula_shape(idx, formula, x, y, w, h, size=26):
    return text_shape(idx, formula, x, y, w, h, size=size, bold=True, color="0F172A", align="ctr")


def picture_shape(idx, rid, name, x, y, w, h):
    return f"""
      <p:pic>
        <p:nvPicPr><p:cNvPr id="{idx}" name="{xesc(name)}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>
        <p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
        <p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
      </p:pic>"""


def fit_image(path, x, y, w, h):
    px_w, px_h = image_size(path)
    ratio = min(w / px_w, h / px_h)
    iw, ih = int(px_w * ratio), int(px_h * ratio)
    return x + (w - iw) // 2, y + (h - ih) // 2, iw, ih


def build_slide_xml(slide, rels):
    shapes = [title_shape(2, slide["title"])]
    next_id = 3

    has_subtitle = bool(slide.get("subtitle"))
    if has_subtitle:
        shapes.append(text_shape(next_id, slide["subtitle"], emu(0.65), emu(1.35), emu(12.0), emu(0.5), 17, color="4B5563"))
        next_id += 1

    layout = slide.get("layout", "image_right")
    bullets = slide.get("bullets", [])
    formula = slide.get("formula")
    image = slide.get("image")
    image2 = slide.get("image2")

    if layout == "image_right":
        bullet_y = emu(1.95) if has_subtitle else emu(1.55)
        bullet_h = emu(4.5) if has_subtitle else emu(4.9)
        if bullets:
            shapes.append(bullets_shape(next_id, bullets, emu(0.75), bullet_y, emu(5.15), bullet_h, 18))
            next_id += 1
        if formula:
            shapes.append(formula_shape(next_id, formula, emu(0.75), emu(5.85), emu(5.15), emu(0.65), 21))
            next_id += 1
        if image:
            rid = rels[image]
            ix, iy, iw, ih = fit_image(image, emu(6.25), emu(1.35), emu(6.55), emu(5.55))
            shapes.append(picture_shape(next_id, rid, image.name, ix, iy, iw, ih))
    elif layout == "image_full":
        if bullets:
            shapes.append(bullets_shape(next_id, bullets, emu(0.75), emu(1.05), emu(12.0), emu(1.05), 16))
            next_id += 1
            iy0, ih0 = emu(2.15), emu(4.75)
        else:
            iy0, ih0 = emu(1.25), emu(5.65)
        if image:
            rid = rels[image]
            ix, iy, iw, ih = fit_image(image, emu(0.65), iy0, emu(12.05), ih0)
            shapes.append(picture_shape(next_id, rid, image.name, ix, iy, iw, ih))
    elif layout == "two_images":
        if bullets:
            shapes.append(bullets_shape(next_id, bullets, emu(0.75), emu(1.1), emu(12.0), emu(0.95), 16))
            next_id += 1
        if image:
            rid = rels[image]
            ix, iy, iw, ih = fit_image(image, emu(0.65), emu(2.15), emu(5.95), emu(4.55))
            shapes.append(picture_shape(next_id, rid, image.name, ix, iy, iw, ih))
            next_id += 1
        if image2:
            rid = rels[image2]
            ix, iy, iw, ih = fit_image(image2, emu(6.75), emu(2.15), emu(5.95), emu(4.55))
            shapes.append(picture_shape(next_id, rid, image2.name, ix, iy, iw, ih))
    elif layout == "text_only":
        if formula:
            shapes.append(formula_shape(next_id, formula, emu(0.9), emu(1.4), emu(11.5), emu(1.0), 30))
            next_id += 1
        if bullets:
            shapes.append(bullets_shape(next_id, bullets, emu(1.15), emu(2.65), emu(11.0), emu(3.7), 20))

    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
    {''.join(shapes)}
  </p:spTree></p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>"""


def rels_xml(entries):
    rels = "\n".join(
        f'<Relationship Id="{rid}" Type="{typ}" Target="{target}"/>' for rid, typ, target in entries
    )
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
{rels}
</Relationships>"""


def content_types(slide_count, media):
    defaults = {
        "rels": "application/vnd.openxmlformats-package.relationships+xml",
        "xml": "application/xml",
    }
    for path in media:
        ctype, ext = media_type(path)
        defaults[ext] = ctype
    default_xml = "\n".join(f'<Default Extension="{ext}" ContentType="{ctype}"/>' for ext, ctype in defaults.items())
    overrides = [
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
        '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
        '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
        '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
        '<Override PartName="/ppt/presProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presProps+xml"/>',
        '<Override PartName="/ppt/viewProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.viewProps+xml"/>',
        '<Override PartName="/ppt/tableStyles.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.tableStyles+xml"/>',
    ]
    overrides += [
        f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        for i in range(1, slide_count + 1)
    ]
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
{default_xml}
{chr(10).join(overrides)}
</Types>"""


def presentation_xml(slide_count):
    sld_ids = "\n".join(f'<p:sldId id="{255 + i}" r:id="rId{i}"/>' for i in range(1, slide_count + 1))
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
  xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
  xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId{slide_count + 1}"/></p:sldMasterIdLst>
  <p:sldIdLst>{sld_ids}</p:sldIdLst>
  <p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}" type="wide"/>
  <p:notesSz cx="6858000" cy="9144000"/>
  <p:defaultTextStyle/>
</p:presentation>"""


def theme_xml():
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Project Theme">
  <a:themeElements>
    <a:clrScheme name="Project"><a:dk1><a:srgbClr val="111827"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="1F2937"/></a:dk2><a:lt2><a:srgbClr val="F9FAFB"/></a:lt2><a:accent1><a:srgbClr val="2563EB"/></a:accent1><a:accent2><a:srgbClr val="059669"/></a:accent2><a:accent3><a:srgbClr val="D97706"/></a:accent3><a:accent4><a:srgbClr val="7C3AED"/></a:accent4><a:accent5><a:srgbClr val="DC2626"/></a:accent5><a:accent6><a:srgbClr val="4B5563"/></a:accent6><a:hlink><a:srgbClr val="2563EB"/></a:hlink><a:folHlink><a:srgbClr val="7C3AED"/></a:folHlink></a:clrScheme>
    <a:fontScheme name="Project"><a:majorFont><a:latin typeface="Aptos Display"/></a:majorFont><a:minorFont><a:latin typeface="Aptos"/></a:minorFont></a:fontScheme>
    <a:fmtScheme name="Project"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst><a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme>
  </a:themeElements>
</a:theme>"""


def static_parts():
    return {
        "_rels/.rels": rels_xml([("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument", "ppt/presentation.xml")]),
        "ppt/theme/theme1.xml": theme_xml(),
        "ppt/presProps.xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:presentationPr xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"/>',
        "ppt/viewProps.xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:viewPr xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"/>',
        "ppt/tableStyles.xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><a:tblStyleLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" def="{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"/>',
        "ppt/slideMasters/slideMaster1.xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld><p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/><p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>',
        "ppt/slideMasters/_rels/slideMaster1.xml.rels": rels_xml([
            ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout", "../slideLayouts/slideLayout1.xml"),
            ("rId2", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme", "../theme/theme1.xml"),
        ]),
        "ppt/slideLayouts/slideLayout1.xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1"><p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>',
        "ppt/slideLayouts/_rels/slideLayout1.xml.rels": rels_xml([("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster", "../slideMasters/slideMaster1.xml")]),
    }


def p(rel):
    return ROOT / rel


slides = [
    {
        "title": "Text-to-Image Generation Using CLIP-Conditioned Diffusion Models",
        "subtitle": "M.Sc. Final Project - The Open University",
        "bullets": ["Shlomi Domnenco", "Supervisors: Dr. Mireille Avigal and Dr. Azaria Cohen"],
        "image": p("image.png"),
        "layout": "image_right",
    },
    {
        "title": "Agenda",
        "bullets": [
            "Motivation and goal",
            "Theory background",
            "Model architecture",
            "Experiments and results",
            "Discussion and conclusion",
        ],
        "layout": "text_only",
    },
    {
        "title": "Motivation",
        "bullets": [
            "Text-to-image generation connects words and images.",
            "The project combines diffusion, CLIP, latent space, VAE, and classifier-free guidance.",
            "The outputs are visual, so progress and failure cases are easy to inspect.",
            "Training becomes harder as the datasets become more complex.",
        ],
        "image": p("outputs/paper_figures/fig1_qualitative_showcase.png"),
        "layout": "image_right",
    },
    {
        "title": "Project Goal and What I Built",
        "bullets": [
            "Goal: generate an image that matches a given text condition.",
            "Implemented a diffusion-based text-to-image pipeline.",
            "Used CLIP embeddings for text conditioning and classifier-free guidance for control.",
            "Tested the system on MNIST, CIFAR-10, WikiArt, and CelebA-HQ.",
        ],
        "image": p("outputs/architecture_diagrams/all_experiments_architecture_overview.png"),
        "layout": "image_right",
    },
    {
        "title": "High-Level Pipeline",
        "bullets": [
            "A text prompt is converted into a numerical embedding.",
            "The diffusion model uses the embedding while denoising.",
            "The final image is guided by the input text.",
        ],
        "image": p("presentation_assets/high_level_pipeline.png"),
        "layout": "image_full",
    },
    {
        "title": "Conditional Generative Modeling",
        "formula": "p_theta(x | c) ~= p_data(x | c)",
        "bullets": [
            "x is an image sample.",
            "c is the condition, such as a text prompt, class label, style, or attribute vector.",
            "The model should generate realistic images that match the condition.",
            "After training, we sample new images from p_theta(x | c).",
        ],
        "layout": "text_only",
    },
    {
        "title": "Why Diffusion Models?",
        "bullets": [
            "Generation is treated as gradual denoising instead of one-shot synthesis.",
            "The training objective is simple and stable: learn to predict noise.",
            "Diffusion models work naturally with text, class, style, and attribute conditioning.",
        ],
        "image": p("research-paper/figures/ddpm_noise.png"),
        "layout": "image_full",
    },
    {
        "title": "DDPM Forward Process",
        "formula": "q(x_t | x_{t-1}) = N(sqrt(1-beta_t) x_{t-1}, beta_t I)",
        "bullets": [
            "Start with a clean training image x_0.",
            "At each timestep, add a small amount of Gaussian noise.",
            "After many steps, the image becomes almost pure noise.",
            "This noising process is fixed, not learned.",
        ],
        "image": p("research-paper/figures/ddpm_noise.png"),
        "layout": "image_right",
    },
    {
        "title": "DDPM Reverse Process and Training Objective",
        "formula": "L = E[ || epsilon - epsilon_theta(x_t, t, c) ||^2 ]",
        "bullets": [
            "The model learns to reverse the noising process.",
            "Instead of predicting the clean image directly, it predicts the added noise.",
            "The condition c guides the denoising prediction.",
        ],
        "image": p("outputs/architecture_diagrams/latex/mnist_pred_noise_t300.png"),
        "image2": p("outputs/architecture_diagrams/latex/mnist_true_noise_t300.png"),
        "layout": "two_images",
    },
    {
        "title": "Sampling Process",
        "bullets": [
            "Start from random noise x_T.",
            "Apply the learned denoiser step by step.",
            "More inference steps usually improve quality but increase runtime.",
        ],
        "image": p("outputs/paper_figures/fig4_inference_steps_ablation.png"),
        "layout": "image_full",
    },
    {
        "title": "UNet Denoiser",
        "bullets": [
            "The UNet predicts the noise in the current noisy sample.",
            "Inputs include the noisy image or latent, timestep, and condition.",
            "Skip connections preserve spatial information during denoising.",
        ],
        "image": p("outputs/architecture_diagrams/mnist_architecture.png"),
        "layout": "image_right",
    },
    {
        "title": "Text Conditioning with CLIP",
        "bullets": [
            "CLIP converts text into embeddings with semantic meaning.",
            "The diffusion model uses these embeddings as conditioning information.",
            "This is how prompts influence the generated image.",
        ],
        "image": p("research-paper/figures/stable_diffusion.png"),
        "layout": "image_right",
    },
    {
        "title": "Classifier-Free Guidance",
        "formula": "eps_hat = eps_uncond + w (eps_cond - eps_uncond)",
        "bullets": [
            "During sampling, the model combines conditional and unconditional predictions.",
            "The guidance scale w controls how strongly the prompt affects the result.",
            "Too little guidance weakens control; too much can reduce visual quality.",
        ],
        "image": p("outputs/paper_figures/fig3_guidance_scale_ablation.png"),
        "layout": "image_full",
    },
    {
        "title": "Latent Diffusion / Stable Diffusion",
        "bullets": [
            "Images are compressed into a latent representation using a VAE.",
            "The diffusion model denoises in latent space instead of pixel space.",
            "The VAE decoder converts the final latent back into an image.",
        ],
        "image": p("research-paper/figures/stable_diffusion.png"),
        "layout": "image_right",
    },
    {
        "title": "Full Architecture and Implementation Setup",
        "bullets": [
            "Main components: VAE, CLIP text encoder, UNet denoiser, and scheduler.",
            "Implemented with PyTorch, Diffusers, Transformers, and Jupyter notebooks.",
            "Experiments were trained and evaluated on GPU/HPC resources.",
        ],
        "image": p("outputs/architecture_diagrams/celeba_hq_architecture.png"),
        "layout": "image_right",
    },
    {
        "title": "Experiment 1: MNIST",
        "bullets": [
            "Task: generate digit images conditioned on text or class prompts.",
            "This validates the basic diffusion and conditioning pipeline on a simple dataset.",
            "Takeaway: the model learns clear digit structure and prompt control.",
        ],
        "image": p("research-paper/figures/experiments/experiment_1/generated_cfg_with_prompt.png"),
        "image2": p("research-paper/figures/experiments/experiment_1/mnist_loss_graph.png"),
        "layout": "two_images",
    },
    {
        "title": "Experiment 2: CIFAR-10",
        "bullets": [
            "Task: generate small natural images conditioned on object classes.",
            "This is harder than MNIST because objects have more texture and variation.",
            "Takeaway: results show class control, but visual quality is more limited.",
        ],
        "image": p("research-paper/figures/experiments/experiment_2/samples.png"),
        "image2": p("research-paper/figures/experiments/experiment_2/samples_w_2.png"),
        "layout": "two_images",
    },
    {
        "title": "Experiment 3: WikiArt",
        "bullets": [
            "Task: generate images conditioned on artistic style.",
            "The model focuses more on color, texture, and style than precise object structure.",
            "Takeaway: guidance scale affects the tradeoff between style adherence and diversity.",
        ],
        "image": p("research-paper/figures/experiments/experiment_3/best_guidance_w1.0_all_styles.png"),
        "image2": p("research-paper/figures/experiments/experiment_3/metrics_vs_guidance_scale.png"),
        "layout": "two_images",
    },
    {
        "title": "Experiment 4: CelebA-HQ and Analysis",
        "bullets": [
            "Task: generate faces conditioned on attributes such as gender, hair color, and accessories.",
            "Latent diffusion improves efficiency for higher-resolution face generation.",
            "Analysis shows how guidance scale and inference steps affect sample quality.",
        ],
        "image": p("outputs/paper_figures/fig6_attribute_grid.png"),
        "image2": p("outputs/paper_figures/fig8_guidance_metrics.png"),
        "layout": "two_images",
    },
    {
        "title": "Inference Needs Tuning, Not Maximization",
        "subtitle": "Guidance scale and requested denoising steps are operating choices, not monotonic quality controls.",
        "bullets": [
            "Moderate classifier-free guidance improved prompt adherence; excessive guidance introduced artifacts and reduced diversity.",
            "More requested DDPM steps did not always improve quality: the scheduler's discrete timestep grid changed with the step count.",
            "In Experiment 4, 300 and 350 steps began at t=897 and t=698, although the sampler supplied pure latent noise.",
            "At these timesteps, training inputs still contain image signal, creating a start-state mismatch and potential visual collapse.",
            "Takeaway: select guidance scale and timestep spacing empirically; do not assume that a larger value is better.",
        ],
        "image": p("outputs/experiment_4/scheduler_start_proof/celeba_high_step_scheduler_mismatch.png"),
        "layout": "image_right",
    },
    {
        "title": "Conclusion",
        "bullets": [
            "Built one CLIP-conditioned diffusion pipeline and scaled it from MNIST to CIFAR-10, WikiArt, and CelebA.",
            "Classifier-free guidance improved prompt control, but required careful tuning of guidance scale and inference steps.",
            "Latent diffusion made 256x256 generation practical by moving denoising into a compact VAE latent space.",
            "Main lesson: image quality is a system property - architecture, data, conditioning, and scheduler choices all matter.",
            "Future work: stronger text encoders, larger training runs, scheduler A/B tests, and broader quantitative evaluation.",
        ],
        "image": p("outputs/paper_figures/fig2_real_vs_generated.png"),
        "layout": "image_right",
    },
]


def build():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    media = []
    for slide in slides:
        for key in ("image", "image2"):
            if slide.get(key) and slide[key].exists() and slide[key] not in media:
                media.append(slide[key])

    media_names = {}
    for i, path in enumerate(media, 1):
        _, ext = media_type(path)
        media_names[path] = f"image{i}.{ext if ext != 'jpeg' else 'jpg'}"

    with ZipFile(PPTX_PATH, "w", ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types(len(slides), media))
        for name, xml in static_parts().items():
            z.writestr(name, xml)

        pres_rels = [(f"rId{i}", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide", f"slides/slide{i}.xml") for i in range(1, len(slides) + 1)]
        pres_rels.append((f"rId{len(slides) + 1}", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster", "slideMasters/slideMaster1.xml"))
        pres_rels.append((f"rId{len(slides) + 2}", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme", "theme/theme1.xml"))
        z.writestr("ppt/presentation.xml", presentation_xml(len(slides)))
        z.writestr("ppt/_rels/presentation.xml.rels", rels_xml(pres_rels))

        for i, slide in enumerate(slides, 1):
            rel_map = {}
            rel_entries = [("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout", "../slideLayouts/slideLayout1.xml")]
            rid_num = 2
            for key in ("image", "image2"):
                img = slide.get(key)
                if img:
                    rel_map[img] = f"rId{rid_num}"
                    rel_entries.append((f"rId{rid_num}", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image", f"../media/{media_names[img]}"))
                    rid_num += 1
            z.writestr(f"ppt/slides/slide{i}.xml", build_slide_xml(slide, rel_map))
            z.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", rels_xml(rel_entries))

        for path in media:
            z.write(path, f"ppt/media/{media_names[path]}")

    print(PPTX_PATH)


if __name__ == "__main__":
    build()
