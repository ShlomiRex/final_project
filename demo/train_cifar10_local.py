"""
Local training for Experiment 2: CIFAR-10 text-to-image with CFG (RTX 3070).

Faithful port of notebooks/02_cifar10_experiment/train1_t2i_cifar10_cfg.ipynb
(same config, same CFG dropout, same optimizer/schedule, same checkpoint format).

Usage:
    .venv310/Scripts/python.exe demo/train_cifar10_local.py            # full 50 epochs
    .venv310/Scripts/python.exe demo/train_cifar10_local.py --start-epoch 21 --resume
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from diffusers import DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
from torchvision.datasets import CIFAR10
import torchvision.transforms as transforms

from config import (
    TRAIN_CIFAR10_CONFIG, UNET_CIFAR10_CONFIG, TOKENIZER_MAX_LENGTH, CLIP_MODEL_NAME,
    CIFAR10_CLASSES, CHECKPOINTS_DIR, DATASET_CACHE_DIR, EXPERIMENT_2_CONFIG,
    get_cifar10_unet_checkpoint_path, ensure_experiment_2_dirs,
)
from models.custom_unet_cifar10 import CustomUNet2DConditionModelCIFAR10

CFG_DROPOUT_PROB = 0.1
NUM_EPOCHS = TRAIN_CIFAR10_CONFIG["num_epochs"]
CHECKPOINT_EVERY = TRAIN_CIFAR10_CONFIG["checkpoint_every_n_epochs"]
LOG = ROOT / "outputs" / "experiment_2" / "train_log.jsonl"

parser = argparse.ArgumentParser()
parser.add_argument("--start-epoch", type=int, default=1)
args = parser.parse_args()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ensure_experiment_2_dirs()
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
LOG.parent.mkdir(parents=True, exist_ok=True)


def log(line: str):
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {line}", flush=True)


# --- Data (identical to notebook cells 7/9/10) ---
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
cifar10_train = CIFAR10(root=str(DATASET_CACHE_DIR), train=True, download=True, transform=transform)


class CIFAR10WithCaptions(Dataset):
    def __init__(self, cifar_dataset, prompt_template):
        self.dataset = cifar_dataset
        self.prompt_template = prompt_template
        self.class_names = CIFAR10_CLASSES

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        caption = self.prompt_template.format(class_name=self.class_names[label])
        return image, caption, label


train_dataset = CIFAR10WithCaptions(cifar10_train, EXPERIMENT_2_CONFIG["prompt_template"])
train_loader = DataLoader(train_dataset, batch_size=TRAIN_CIFAR10_CONFIG["batch_size"],
                          shuffle=True, num_workers=0, pin_memory=True)

# --- Models (identical to notebook cells 13-17) ---
unet = CustomUNet2DConditionModelCIFAR10().to(DEVICE)
text_encoder = CLIPTextModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE)
tokenizer = CLIPTokenizer.from_pretrained(CLIP_MODEL_NAME)
text_encoder.requires_grad_(False)
text_encoder.eval()

noise_scheduler = DDPMScheduler(beta_schedule=TRAIN_CIFAR10_CONFIG["beta_schedule"],
                                num_train_timesteps=TRAIN_CIFAR10_CONFIG["num_train_timesteps"])
optimizer = torch.optim.AdamW(unet.parameters(), lr=TRAIN_CIFAR10_CONFIG["learning_rate"])

log(f"device={DEVICE} params={sum(p.numel() for p in unet.parameters()):,} "
    f"batches/epoch={len(train_loader)} epochs={NUM_EPOCHS}")


def save_checkpoint(epoch, unet, optimizer, loss_history):
    path = get_cifar10_unet_checkpoint_path(epoch)
    torch.save({"epoch": epoch, "unet_state_dict": unet.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss_history": loss_history}, path)
    log(f"saved {path.name}")
    # Disk is tight: keep the last 3 epoch checkpoints + every 10th (milestones)
    keep = set()
    ckpts = {}
    for p in CHECKPOINTS_DIR.glob("cifar10_unet_checkpoint_epoch_*.pt"):
        e = int(str(p).split("_")[-1].split(".")[0])
        ckpts[e] = p
    for e in sorted(ckpts)[-3:]:
        keep.add(e)
    for e in ckpts:
        if e % 10 == 0:
            keep.add(e)
    for e, p in ckpts.items():
        if e not in keep:
            p.unlink()
            log(f"pruned {p.name} (disk space; milestones + last 3 kept)")


def train_one_epoch(epoch):
    unet.train()
    total_loss, num_batches = 0.0, 0
    for images, captions, _ in train_loader:
        images = images.to(DEVICE, non_blocking=True)
        batch_size = images.shape[0]
        drop_mask = torch.rand(batch_size) < CFG_DROPOUT_PROB
        captions_with_dropout = ["" if drop_mask[i] else captions[i] for i in range(batch_size)]
        text_input = tokenizer(captions_with_dropout, padding="max_length",
                               max_length=TOKENIZER_MAX_LENGTH, truncation=True, return_tensors="pt")
        text_embeddings = text_encoder(text_input.input_ids.to(DEVICE))[0]
        noise = torch.randn_like(images)
        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                  (batch_size,), device=DEVICE).long()
        noisy_images = noise_scheduler.add_noise(images, noise, timesteps)
        noise_pred = unet(noisy_images, timesteps, encoder_hidden_states=text_embeddings).sample
        loss = F.mse_loss(noise_pred, noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        num_batches += 1
    return total_loss / num_batches


# Resume support: load optimizer + loss history from the latest available checkpoint
loss_history = []
if args.start_epoch > 1:
    latest = max((p for p in CHECKPOINTS_DIR.glob("cifar10_unet_checkpoint_epoch_*.pt")),
                 key=lambda p: int(str(p).split("_")[-1].split(".")[0]))
    ckpt = torch.load(str(latest), map_location=DEVICE, weights_only=False)
    unet.load_state_dict(ckpt["unet_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    loss_history = ckpt.get("loss_history", [])
    log(f"resumed from {latest.name} (loss history {len(loss_history)} entries)")

start = time.time()
for epoch in range(args.start_epoch, NUM_EPOCHS + 1):
    t0 = time.time()
    avg_loss = train_one_epoch(epoch)
    loss_history.append(avg_loss)
    dt = time.time() - t0
    log(f"epoch {epoch}/{NUM_EPOCHS} loss={avg_loss:.4f} time={dt:.0f}s "
        f"eta_total={(time.time()-start)/(epoch-args.start_epoch+1)*(NUM_EPOCHS-epoch)/60:.0f}min_left")
    with open(LOG, "a") as f:
        f.write(json.dumps({"epoch": epoch, "loss": avg_loss, "time_s": round(dt, 1)}) + "\n")
    if epoch % CHECKPOINT_EVERY == 0 or epoch == NUM_EPOCHS:
        save_checkpoint(epoch, unet, optimizer, loss_history)

log(f"TRAINING COMPLETE in {(time.time()-start)/3600:.2f}h, final loss {loss_history[-1]:.4f}")
