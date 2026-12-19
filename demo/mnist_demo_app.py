"""
Interactive Gradio demo for Experiment 1: MNIST Text-to-Image with CFG.

Uses the original trained checkpoint (checkpoints/train1_unet_checkpoint_epoch_20.pt)
and preserves the notebook inference behavior exactly:
- CLIP text encoder (openai/clip-vit-base-patch32), tokenizer max_length=8
- DDPM scheduler, squaredcos_cap_v2, 1000 train timesteps
- Pixel-space diffusion (no VAE), 28x28 grayscale
- CFG: noise_pred = uncond + w * (text - uncond)
- Seed set ONCE per generation (not inside the loop), as in the notebook
"""

import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr
import numpy as np
import torch
from PIL import Image
from diffusers import DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer

from config import CHECKPOINTS_DIR
from models.custom_unet import CustomUNet2DConditionModel

# ----------------------------------------------------------------------------
# Model loading (once at startup)
# ----------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = CHECKPOINTS_DIR / "train1_unet_checkpoint_epoch_20.pt"

TOKENIZER_MAX_LENGTH = 8
NUM_TRAIN_TIMESTEPS = 1000
BETA_SCHEDULE = "squaredcos_cap_v2"

print(f"Device: {DEVICE}")
print(f"Loading checkpoint: {CHECKPOINT_PATH}")

unet = CustomUNet2DConditionModel().to(DEVICE)
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
unet.load_state_dict(checkpoint["unet_state_dict"], strict=True)  # strict validation
unet.eval()
CKPT_EPOCH = checkpoint.get("epoch", "?")

text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
text_encoder.requires_grad_(False)
text_encoder.eval()

NUM_PARAMS = sum(p.numel() for p in unet.parameters())
print(f"Loaded model from epoch {CKPT_EPOCH} | params: {NUM_PARAMS:,} | strict state-dict OK")

LAST_SEED = {"value": None}
LAST_TIMING = {"steps_per_sec": None}

SAVE_DIR = PROJECT_ROOT / "outputs" / "demo_saved"
SAVE_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# Inference — mirrors inference1_t2i_mnist_cfg.ipynb (CFG cell)
# ----------------------------------------------------------------------------
@torch.no_grad()
def generate(prompt: str, guidance_scale: float, num_inference_steps: int,
             seed: int, num_images: int):
    seed = int(seed)
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    LAST_SEED["value"] = seed

    # Tokenize + encode conditional prompt
    text_input = tokenizer([prompt], padding="max_length",
                           max_length=TOKENIZER_MAX_LENGTH, truncation=True,
                           return_tensors="pt")
    text_embeddings = text_encoder(text_input.input_ids.to(DEVICE))[0]

    # Unconditional embeddings for CFG
    uncond_input = tokenizer([""] * num_images, padding="max_length",
                             max_length=TOKENIZER_MAX_LENGTH, return_tensors="pt")
    uncond_embeddings = text_encoder(uncond_input.input_ids.to(DEVICE))[0]
    # cond must repeat per image: cat([uncond(N), cond(N)]) -> 2N batch for CFG
    text_embeddings = torch.cat([uncond_embeddings,
                                 text_embeddings.repeat(num_images, 1, 1)])

    latents = torch.randn((num_images, unet.config.in_channels, 28, 28), device=DEVICE)

    scheduler = DDPMScheduler(beta_schedule=BETA_SCHEDULE,
                              num_train_timesteps=NUM_TRAIN_TIMESTEPS)
    scheduler.set_timesteps(num_inference_steps)

    t0 = time.time()
    for t in scheduler.timesteps:
        latent_model_input = torch.cat([latents] * 2)
        latent_model_input = scheduler.scale_model_input(latent_model_input, t)
        noise_pred = unet(latent_model_input, t,
                          encoder_hidden_states=text_embeddings).sample
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        latents = scheduler.step(noise_pred, t, latents).prev_sample
    elapsed = time.time() - t0
    LAST_TIMING["steps_per_sec"] = num_inference_steps / elapsed if elapsed > 0 else None

    image = (latents / 2 + 0.5).clamp(0, 1)
    return image, elapsed


def to_gallery(images_tensor):
    """Return (display_img_upscaled, [28x28 PIL images], metadata)."""
    batch = images_tensor.squeeze(1).detach().cpu().numpy()  # (N, 28, 28)
    pil_images = []
    displays = []
    for arr in batch:
        u8 = (arr * 255).round().astype("uint8")
        img28 = Image.fromarray(u8, mode="L")
        pil_images.append(img28)
        # Nearest-neighbor upscale for on-screen clarity
        displays.append(img28.resize((280, 280), Image.NEAREST))
    return displays


# ----------------------------------------------------------------------------
# Gradio UI
# ----------------------------------------------------------------------------
device_label = (f"GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})"
                if DEVICE.type == "cuda" else "CPU (no CUDA available)")


def run_generation(prompt, guidance, steps, seed, num_images, randomize):
    if randomize or seed is None or seed < 0:
        seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
    num_images = int(num_images)
    tensor, elapsed = generate(prompt, float(guidance), int(steps), int(seed), num_images)
    displays = to_gallery(tensor)
    info = (f"Device: {device_label} | checkpoint epoch {CKPT_EPOCH} | "
            f"{int(steps)} steps x {num_images} img(s) in {elapsed:.2f}s "
            f"({int(steps)/elapsed:.1f} steps/s) | seed {int(seed)}")
    return displays, info, int(seed), tensor


def save_images(images_tensor, prompt, seed, guidance):
    if images_tensor is None:
        return "Nothing to save yet — generate first."
    stamp = time.strftime("%Y%m%d_%H%M%S")
    safe_prompt = "".join(c if c.isalnum() else "_" for c in prompt)[:40] or "empty"
    saved = []
    batch = images_tensor.squeeze(1).detach().cpu().numpy()
    for i, arr in enumerate(batch):
        u8 = (arr * 255).round().astype("uint8")
        path = SAVE_DIR / f"{stamp}_seed{seed}_cfg{guidance}_{safe_prompt}_{i}.png"
        Image.fromarray(u8, mode="L").save(path)  # original 28x28 PNG
        saved.append(str(path))
    return "Saved:\n" + "\n".join(saved)


with gr.Blocks(title="MNIST T2I — Experiment 1 Demo") as demo:
    gr.Markdown(f"# MNIST Text-to-Image (CFG) — Experiment 1\n"
                f"Checkpoint: `train1_unet_checkpoint_epoch_20.pt` (epoch {CKPT_EPOCH}, "
                f"{NUM_PARAMS:,} params) | {device_label}")
    tensor_state = gr.State(None)

    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(label="Prompt", value="A handwritten digit 5")
            guidance = gr.Slider(0, 100, value=5, step=0.5, label="CFG guidance scale")
            steps = gr.Slider(1, 1000, value=50, step=1, label="Inference steps (DDPM)")
            with gr.Row():
                seed = gr.Number(value=422, label="Seed", precision=0)
                randomize = gr.Checkbox(value=False, label="Randomize seed")
            num_images = gr.Slider(1, 10, value=1, step=1, label="Number of images")
            gen_btn = gr.Button("Generate", variant="primary")
            save_btn = gr.Button("Save images (28x28 PNG)")
            save_out = gr.Textbox(label="Save status", lines=3)
        with gr.Column():
            gallery = gr.Gallery(label="Generated images", columns=5, height=320)
            info = gr.Markdown()

    gen_btn.click(run_generation,
                  inputs=[prompt, guidance, steps, seed, num_images, randomize],
                  outputs=[gallery, info, seed, tensor_state])
    save_btn.click(save_images, inputs=[tensor_state, prompt, seed, guidance],
                   outputs=[save_out])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
