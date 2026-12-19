"""
Interactive Gradio demo for Experiment 2: CIFAR-10 Text-to-Image with CFG.

Mirrors demo/mnist_demo_app.py, using the local epoch-50 CIFAR-10 checkpoint.
Same inference behavior as notebooks/02_cifar10_experiment/train1_t2i_cifar10_cfg.ipynb:
CLIP (max_length=8), DDPM squaredcos_cap_v2/1000 steps, pixel-space 32x32 RGB, CFG.
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr
import torch
from PIL import Image
from diffusers import DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer

from config import CHECKPOINTS_DIR, CIFAR10_CLASSES
from models.custom_unet_cifar10 import CustomUNet2DConditionModelCIFAR10

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = CHECKPOINTS_DIR / "cifar10_unet_checkpoint_epoch_50.pt"
TOKENIZER_MAX_LENGTH = 8

print(f"Device: {DEVICE}")
print(f"Loading checkpoint: {CHECKPOINT_PATH}")

unet = CustomUNet2DConditionModelCIFAR10().to(DEVICE)
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
unet.load_state_dict(checkpoint["unet_state_dict"], strict=True)
unet.eval()
CKPT_EPOCH = checkpoint.get("epoch", "?")

text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
text_encoder.requires_grad_(False)
text_encoder.eval()

NUM_PARAMS = sum(p.numel() for p in unet.parameters())
print(f"Loaded epoch {CKPT_EPOCH} | params: {NUM_PARAMS:,} | strict OK")

SAVE_DIR = PROJECT_ROOT / "outputs" / "demo_saved_cifar10"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_PROMPTS = [f"A photo of a {c}" for c in CIFAR10_CLASSES]


@torch.no_grad()
def generate(prompt: str, guidance_scale: float, num_inference_steps: int,
             seed: int, num_images: int):
    seed = int(seed)
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    ti = tokenizer([prompt], padding="max_length", max_length=TOKENIZER_MAX_LENGTH,
                   truncation=True, return_tensors="pt")
    ce = text_encoder(ti.input_ids.to(DEVICE))[0]
    ui = tokenizer([""] * num_images, padding="max_length",
                   max_length=TOKENIZER_MAX_LENGTH, return_tensors="pt")
    ue = text_encoder(ui.input_ids.to(DEVICE))[0]
    # cond must repeat per image: cat([uncond(N), cond(N)]) -> 2N batch for CFG
    emb = torch.cat([ue, ce.repeat(num_images, 1, 1)])

    latents = torch.randn((num_images, 3, 32, 32), device=DEVICE)
    scheduler = DDPMScheduler(beta_schedule="squaredcos_cap_v2", num_train_timesteps=1000)
    scheduler.set_timesteps(num_inference_steps)

    t0 = time.time()
    for t in scheduler.timesteps:
        lmi = scheduler.scale_model_input(torch.cat([latents] * 2), t)
        pred = unet(lmi, t, encoder_hidden_states=emb).sample
        u, c = pred.chunk(2)
        latents = scheduler.step(u + guidance_scale * (c - u), t, latents).prev_sample
    elapsed = time.time() - t0

    return (latents / 2 + 0.5).clamp(0, 1), elapsed


def to_gallery(tensor):
    batch = tensor.permute(0, 2, 3, 1).detach().cpu().numpy()
    return [(Image.fromarray((a * 255).round().astype("uint8")).resize((256, 256), Image.NEAREST))
            for a in batch]


device_label = (f"GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})"
                if DEVICE.type == "cuda" else "CPU (no CUDA available)")


def run_generation(prompt, guidance, steps, seed, num_images, randomize):
    if randomize or seed is None or seed < 0:
        seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
    tensor, elapsed = generate(prompt, float(guidance), int(steps), int(seed), int(num_images))
    info = (f"Device: {device_label} | checkpoint epoch {CKPT_EPOCH} | "
            f"{int(steps)} steps x {int(num_images)} img(s) in {elapsed:.2f}s | seed {int(seed)}")
    return to_gallery(tensor), info, int(seed), tensor


def save_images(images_tensor, prompt, seed, guidance):
    if images_tensor is None:
        return "Nothing to save yet — generate first."
    stamp = time.strftime("%Y%m%d_%H%M%S")
    safe = "".join(c if c.isalnum() else "_" for c in prompt)[:40] or "empty"
    paths = []
    for i, arr in enumerate(images_tensor.permute(0, 2, 3, 1).detach().cpu().numpy()):
        u8 = (arr * 255).round().astype("uint8")
        p = SAVE_DIR / f"{stamp}_seed{seed}_cfg{guidance}_{safe}_{i}.png"
        Image.fromarray(u8).save(p)  # original 32x32 PNG
        paths.append(str(p))
    return "Saved:\n" + "\n".join(paths)


with gr.Blocks(title="CIFAR-10 T2I — Experiment 2 Demo") as demo:
    gr.Markdown(f"# CIFAR-10 Text-to-Image (CFG) — Experiment 2\n"
                f"Checkpoint: `cifar10_unet_checkpoint_epoch_50.pt` (epoch {CKPT_EPOCH}, "
                f"{NUM_PARAMS:,} params, trained locally on RTX 3070) | {device_label}")
    tensor_state = gr.State(None)

    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(label="Prompt", value="A photo of a cat",
                                placeholder="e.g. A photo of a horse")
            gr.Markdown("Trained class prompts: " + " · ".join(f"`{p}`" for p in DEFAULT_PROMPTS))
            guidance = gr.Slider(0, 100, value=5, step=0.5, label="CFG guidance scale")
            steps = gr.Slider(1, 1000, value=50, step=1, label="Inference steps (DDPM)")
            with gr.Row():
                seed = gr.Number(value=422, label="Seed", precision=0)
                randomize = gr.Checkbox(value=False, label="Randomize seed")
            num_images = gr.Slider(1, 10, value=1, step=1, label="Number of images")
            gen_btn = gr.Button("Generate", variant="primary")
            save_btn = gr.Button("Save images (32x32 PNG)")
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
    demo.launch(server_name="127.0.0.1", server_port=7861, inbrowser=True)
