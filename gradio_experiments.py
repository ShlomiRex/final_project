"""Gradio inference UI for the four trained text-to-image experiments."""

from __future__ import annotations

import gc
import re
import time
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from diffusers import DDPMScheduler
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

from config import CHECKPOINTS_DIR, CLIP_MODEL_NAME, TOKENIZER_MAX_LENGTH, VAE_CONFIG
from models.custom_unet import CustomUNet2DConditionModel
from models.custom_unet_cifar10 import CustomUNet2DConditionModelCIFAR10
from models.custom_unet_wikiart import CustomUNet2DConditionModelWikiArt
from models.custom_unet_celeba_ldm import CustomUNet2DConditionModelCelebaLDM
from models.vae_wrapper import VAEWrapper


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_TIMESTEPS = 1000
BETA_SCHEDULE = "squaredcos_cap_v2"
EXPERIMENTS = {
    "Experiment 1 — MNIST (28×28 grayscale)": {
        "prefix": "train1_unet_checkpoint_epoch_",
        "model": CustomUNet2DConditionModel,
        "shape": (1, 28, 28),
        "prompt": "A handwritten digit 5",
        "guidance": 5.0,
        "steps": 50,
        "micro_batch": 10,
        "vae": False,
    },
    "Experiment 2 — CIFAR-10 (32×32 RGB)": {
        "prefix": "cifar10_unet_checkpoint_epoch_",
        "model": CustomUNet2DConditionModelCIFAR10,
        "shape": (3, 32, 32),
        "prompt": "A photo of a cat",
        "guidance": 5.0,
        "steps": 50,
        "micro_batch": 4,
        "vae": False,
    },
    "Experiment 3 — WikiArt (128×128 RGB)": {
        "prefix": "wikiart_unet_checkpoint_epoch_",
        "model": CustomUNet2DConditionModelWikiArt,
        "shape": (3, 128, 128),
        "prompt": "A painting in the style of Impressionism",
        "guidance": 7.5,
        "steps": 50,
        "micro_batch": 1,
        "vae": False,
    },
    "Experiment 4 — CelebA-HQ latent diffusion (256×256 RGB)": {
        "prefix": "celeba_ldm_unet_checkpoint_epoch_",
        "model": CustomUNet2DConditionModelCelebaLDM,
        "shape": (4, 32, 32),
        "prompt": "A portrait photo of a person",
        "guidance": 7.5,
        "steps": 50,
        "micro_batch": 2,
        "vae": True,
    },
}

if DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True

tokenizer = CLIPTokenizer.from_pretrained(CLIP_MODEL_NAME)
text_encoder = CLIPTextModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE).eval()
text_encoder.requires_grad_(False)
vae = None
if any(item["vae"] for item in EXPERIMENTS.values()):
    vae = VAEWrapper(
        pretrained_model=VAE_CONFIG["pretrained_model"],
        scale_factor=VAE_CONFIG["scale_factor"],
        device=DEVICE,
    ).eval()

loaded_name: str | None = None
loaded_unet = None
loaded_checkpoint: Path | None = None


def latest_checkpoint(prefix: str) -> Path:
    candidates = list(CHECKPOINTS_DIR.glob(f"{prefix}*.pt"))
    if not candidates:
        raise FileNotFoundError(f"No checkpoint matching {prefix}*.pt in {CHECKPOINTS_DIR}")
    final = CHECKPOINTS_DIR / f"{prefix}final.pt"
    if final.exists():
        return final

    def epoch(path: Path) -> int:
        match = re.fullmatch(re.escape(prefix) + r"(\d+)\.pt", path.name)
        return int(match.group(1)) if match else -1

    numeric = [(epoch(path), path) for path in candidates]
    numeric = [(value, path) for value, path in numeric if value >= 0]
    if not numeric:
        raise FileNotFoundError(f"No numeric checkpoints found for prefix {prefix}")
    return max(numeric, key=lambda item: item[0])[1]


def load_experiment(name: str):
    global loaded_name, loaded_unet, loaded_checkpoint
    if name == loaded_name and loaded_unet is not None:
        return loaded_unet, loaded_checkpoint
    if loaded_unet is not None:
        del loaded_unet
        loaded_unet = None
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    cfg = EXPERIMENTS[name]
    checkpoint_path = latest_checkpoint(cfg["prefix"])
    model = cfg["model"]().to(DEVICE)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    state = checkpoint.get(
        "unet_state_dict", checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    ) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state, strict=True)
    model.eval()
    loaded_name, loaded_unet, loaded_checkpoint = name, model, checkpoint_path
    print(f"Loaded {name}: {checkpoint_path}", flush=True)
    return model, checkpoint_path


def as_pil(images: torch.Tensor, grayscale: bool) -> list[Image.Image]:
    result = []
    for tensor in images.detach().cpu().clamp(0, 1):
        array = (tensor.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        if grayscale:
            image = Image.fromarray(array[:, :, 0], mode="L")
            result.append(image.resize((280, 280), Image.Resampling.NEAREST))
        else:
            result.append(Image.fromarray(array, mode="RGB"))
    return result


@torch.inference_mode()
def generate(name: str, prompt: str, guidance: float, steps: int,
             count: int, seed: int):
    if not prompt.strip():
        raise gr.Error("Enter a prompt first.")
    cfg = EXPERIMENTS[name]
    count, steps, seed = int(count), int(steps), int(seed)
    model, checkpoint_path = load_experiment(name)
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    start = time.perf_counter()
    image_chunks = []
    remaining = count
    while remaining:
        chunk_size = min(remaining, cfg["micro_batch"])
        tokens = tokenizer(
            [prompt] * chunk_size, padding="max_length", max_length=TOKENIZER_MAX_LENGTH,
            truncation=True, return_tensors="pt",
        )
        conditional = text_encoder(tokens.input_ids.to(DEVICE)).last_hidden_state
        empty = tokenizer(
            [""] * chunk_size, padding="max_length", max_length=TOKENIZER_MAX_LENGTH,
            return_tensors="pt",
        )
        unconditional = text_encoder(empty.input_ids.to(DEVICE)).last_hidden_state
        embeddings = torch.cat([unconditional, conditional])

        scheduler = DDPMScheduler(
            beta_schedule=BETA_SCHEDULE,
            num_train_timesteps=TRAIN_TIMESTEPS,
        )
        scheduler.set_timesteps(steps, device=DEVICE)
        latents = torch.randn(
            (chunk_size, *cfg["shape"]), device=DEVICE, generator=generator
        )
        for timestep in scheduler.timesteps:
            doubled = scheduler.scale_model_input(torch.cat([latents, latents]), timestep)
            prediction = model(doubled, timestep, encoder_hidden_states=embeddings).sample
            pred_uncond, pred_text = prediction.chunk(2)
            prediction = pred_uncond + float(guidance) * (pred_text - pred_uncond)
            latents = scheduler.step(
                prediction, timestep, latents, generator=generator
            ).prev_sample

        chunk_images = vae.decode(latents) if cfg["vae"] else latents
        image_chunks.append((chunk_images / 2 + 0.5).clamp(0, 1).cpu())
        remaining -= chunk_size
    images = torch.cat(image_chunks)
    elapsed = time.perf_counter() - start
    gallery = as_pil(images, grayscale=(name.startswith("Experiment 1")))
    info = (f"Checkpoint: `{checkpoint_path.name}` · {steps} DDPM steps · "
            f"{count} image(s) · CFG {guidance:g} · seed {seed} · {elapsed:.1f}s · "
            f"{torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'}")
    return gallery, info


def experiment_defaults(name: str):
    cfg = EXPERIMENTS[name]
    return (
        cfg["prompt"], cfg["guidance"], cfg["steps"],
        gr.update(maximum=10, value=1),
    )


default_name = next(iter(EXPERIMENTS))
with gr.Blocks(title="Text-to-Image Experiments 1–4") as demo:
    gr.Markdown("# Text-to-Image Experiments 1–4\nChoose an experiment; its highest epoch checkpoint is loaded on demand.")
    with gr.Row():
        with gr.Column(scale=1):
            experiment = gr.Dropdown(list(EXPERIMENTS), value=default_name, label="Experiment")
            prompt = gr.Textbox(value=EXPERIMENTS[default_name]["prompt"], label="Text prompt", lines=2)
            guidance = gr.Slider(0, 20, value=EXPERIMENTS[default_name]["guidance"], step=0.5, label="CFG guidance scale")
            steps = gr.Slider(1, 1000, value=50, step=1, label="Inference steps")
            count = gr.Slider(1, 10, value=1, step=1, label="Number of images (max 10)")
            seed = gr.Number(value=422, precision=0, label="Seed")
            generate_button = gr.Button("Generate", variant="primary")
        with gr.Column(scale=2):
            gallery = gr.Gallery(label="Generated images", columns=3, height=500)
            status = gr.Markdown()
    experiment.change(experiment_defaults, inputs=experiment, outputs=[prompt, guidance, steps, count])
    generate_button.click(generate, inputs=[experiment, prompt, guidance, steps, count, seed], outputs=[gallery, status])


if __name__ == "__main__":
    print(f"Starting Gradio on {DEVICE}; checkpoints: {CHECKPOINTS_DIR}", flush=True)
    demo.queue(max_size=8).launch(server_name="0.0.0.0", server_port=int(__import__("os").environ.get("GRADIO_PORT", "7860")), share=False)
