"""Build the standalone Experiment 4 checkpoint-evaluation notebook."""

from pathlib import Path
import nbformat as nbf


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "evaluation6_all_checkpoints_50_images.ipynb"

nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3 (ipykernel)",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3"},
}

cells = []

cells.append(nbf.v4.new_markdown_cell(r"""# Experiment 4 — evaluate every checkpoint on 50 generated images

This notebook evaluates the CelebA text-conditioned latent diffusion model at **every numeric checkpoint** using the same fixed 50 prompts, real reference images, initial-noise seeds, scheduler, guidance scale, and inference-step count.

## Primary evaluation panel

| Question | Metric | Direction |
|---|---|---|
| Do generated images match their prompts? | CLIP text–image score + 95% bootstrap CI | Higher is better |
| Can the image retrieve its own prompt from the 50-caption set? | CLIP R-Precision@1 | Higher is better |
| Does the generated distribution resemble CelebA? | KID (primary distribution metric) | Lower is better |
| Familiar but small-sample distribution diagnostic | FID-50 | Lower is better |
| Are samples varied rather than collapsed? | Pairwise LPIPS diversity | Higher is more diverse, not automatically better |
| Are images recognizable and varied to Inception? | Inception Score | Higher is better |
| Do images collapse into clipping or high-frequency artifacts? | clipped-pixel fraction and Laplacian energy | Diagnostic only |

**Important limitation:** 50 images are enough for checkpoint trends and paired CLIP statistics, but not for a publication-grade FID. FID-50 is strongly biased and noisy. Report it explicitly as **FID-50 (exploratory)** and treat KID plus its uncertainty as the better small-sample distribution statistic. For the thesis/paper, rerun the final few checkpoints with at least 1,000–10,000 images.

The 50 real reference images come from the same CelebA training split because this project did not define a held-out split. Therefore these scores measure fit to the training distribution, not generalization to unseen identities.

## SLURM behavior

The notebook detects `SLURM_ARRAY_TASK_ID` and `SLURM_ARRAY_TASK_COUNT`. A job array automatically partitions checkpoints as `checkpoints[task_id::task_count]`. Each completed checkpoint writes its own JSON/CSV file, so interrupted runs resume safely and independent array jobs do not share a mutable results file.

Example batch command (adapt the partition, time, memory, and environment to your cluster):

```bash
#SBATCH --gres=gpu:1
#SBATCH --array=0-9
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00

jupyter nbconvert --to notebook --execute \
  evaluation6_all_checkpoints_50_images.ipynb \
  --output "evaluation6_executed_task_${SLURM_ARRAY_TASK_ID}.ipynb" \
  --ExecutePreprocessor.timeout=-1
```

After the array completes, rerun the notebook once outside an array. Resume markers skip generation, and the final cells aggregate all checkpoint JSON files into the definitive CSV and figures.
"""))

cells.append(nbf.v4.new_code_cell(r"""# Optional, run once in the same environment if a dependency is missing.
# %pip install "torchmetrics[image]>=1.3" "torch-fidelity>=0.3" "lpips>=0.1.4" seaborn
"""))

cells.append(nbf.v4.new_code_cell(r"""# Configuration — edit this cell before submitting the SLURM job
from pathlib import Path
import os

PROJECT_ROOT = next(
    path for path in (Path.cwd(), *Path.cwd().parents)
    if (path / "stable_diffusion_research").is_dir()
)

NUM_IMAGES = 50
GENERATION_BATCH_SIZE = 5       # lower to 1–2 if GPU memory is limited
METRIC_BATCH_SIZE = 10
NUM_INFERENCE_STEPS = 100       # Experiment 4 final-generation setting
GUIDANCE_SCALE = 3.0
TIMESTEP_SPACING = "leading"    # reproduces the original Experiment 4 scheduler
EVAL_SEED = 20260721
USE_AMP = True
SAVE_ALL_IMAGES = False         # montage is always saved; True stores all 5,000 PNGs
FORCE_RECOMPUTE = False

# Optional checkpoint filter. None means every numeric checkpoint.
MIN_EPOCH_NUMBER = None
MAX_EPOCH_NUMBER = None
CHECKPOINT_STRIDE = 1

# Local caches: no model download should be needed on a compute node.
HF_CACHE = PROJECT_ROOT / "dataset_cache" / "huggingface"
os.environ.setdefault("HF_HOME", str(HF_CACHE))
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_CACHE / "transformers"))
os.environ.setdefault("HF_DATASETS_CACHE", str(PROJECT_ROOT / "dataset_cache"))

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "experiment_4" / "checkpoint_evaluation_50"
RESULTS_DIR = OUTPUT_DIR / "per_checkpoint"
MONTAGE_DIR = OUTPUT_DIR / "montages"
IMAGE_DIR = OUTPUT_DIR / "generated_images"
for directory in (OUTPUT_DIR, RESULTS_DIR, MONTAGE_DIR, IMAGE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

print(f"Output: {OUTPUT_DIR}")
print(f"Protocol: {NUM_IMAGES} images/checkpoint, {NUM_INFERENCE_STEPS} DDPM steps, CFG={GUIDANCE_SCALE}")
"""))

cells.append(nbf.v4.new_code_cell(r"""# Imports and reproducibility
import sys, re, json, math, random, gc, time, itertools
from contextlib import nullcontext

sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision.utils import make_grid, save_image
from PIL import Image
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from datasets import load_dataset
from diffusers import DDPMScheduler
from transformers import CLIPModel, CLIPTokenizer, CLIPImageProcessor
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance
from torchmetrics.image.inception import InceptionScore
import lpips

from config import (
    CHECKPOINTS_DIR, DATASET_CACHE_DIR, CELEBA_DATASET_NAME, CLIP_MODEL_NAME,
    TOKENIZER_MAX_LENGTH, EXPERIMENT_4_CONFIG, INFERENCE_CONFIG,
    UNET_CELEBA_LDM_CHECKPOINT_PREFIX,
)
from models.custom_unet_celeba_ldm import CustomUNet2DConditionModelCelebaLDM
from models.vae_wrapper import VAEWrapper
from custom_datasets.celeba_hq_dataset import CelebAHQWithCaptions

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(EVAL_SEED)
np.random.seed(EVAL_SEED)
random.seed(EVAL_SEED)
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True
    print(f"PyTorch {torch.__version__}; device={torch.cuda.get_device_name(0)}")
    print(f"CUDA memory={torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
else:
    print("CPU-only session detected. Setup and inspection cells are available, but do not run model loading or evaluation here.")
    print("Submit the notebook to a CUDA SLURM node for generation and metrics.")
"""))

cells.append(nbf.v4.new_code_cell(r"""# GPU / SLURM diagnostic — run this cell and keep its output if CUDA is unavailable.
import socket, subprocess

def shell_text(command):
    completed = subprocess.run(command, shell=True, text=True, capture_output=True)
    return (completed.stdout or completed.stderr).strip()

diagnostic = {
    "hostname": socket.gethostname(),
    "SLURM_JOB_ID": os.environ.get("SLURM_JOB_ID", "<unset>"),
    "SLURM_STEP_ID": os.environ.get("SLURM_STEP_ID", "<unset>"),
    "SLURM_JOB_GPUS": os.environ.get("SLURM_JOB_GPUS", "<unset>"),
    "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
    "torch_cuda_available": torch.cuda.is_available(),
    "torch_cuda_device_count": torch.cuda.device_count(),
    "torch_cuda_build": torch.version.cuda,
    "nvidia_smi": shell_text("nvidia-smi -L"),
}
for key, value in diagnostic.items():
    print(f"{key}: {value}")

if not torch.cuda.is_available():
    print("\nDiagnosis: this *kernel process* has no GPU access. Restart the kernel only after launching Jupyter inside a GPU SLURM allocation.")
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 1. Discover and shard checkpoints

Checkpoint filenames store a zero-based epoch index: `epoch_4.pt` is the checkpoint after epoch 5. The duplicate `final.pt` is excluded. Set a SLURM array (for example `--array=0-9`) to divide the 100 checkpoints over 10 jobs.
"""))

cells.append(nbf.v4.new_code_cell(r"""def checkpoint_epoch_index(path: Path) -> int:
    match = re.search(r"epoch_(\d+)\.pt$", path.name)
    return int(match.group(1)) if match else -1

all_checkpoints = [
    p for p in CHECKPOINTS_DIR.glob(f"{UNET_CELEBA_LDM_CHECKPOINT_PREFIX}*.pt")
    if checkpoint_epoch_index(p) >= 0
]
all_checkpoints.sort(key=checkpoint_epoch_index)

if MIN_EPOCH_NUMBER is not None:
    all_checkpoints = [p for p in all_checkpoints if checkpoint_epoch_index(p) + 1 >= MIN_EPOCH_NUMBER]
if MAX_EPOCH_NUMBER is not None:
    all_checkpoints = [p for p in all_checkpoints if checkpoint_epoch_index(p) + 1 <= MAX_EPOCH_NUMBER]
all_checkpoints = all_checkpoints[::CHECKPOINT_STRIDE]

array_task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
array_task_count = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", "1"))
if not 0 <= array_task_id < array_task_count:
    raise ValueError(f"Invalid array task {array_task_id}/{array_task_count}")
task_checkpoints = all_checkpoints[array_task_id::array_task_count]

print(f"Found {len(all_checkpoints)} checkpoints in the complete filtered protocol.")
print(f"This task {array_task_id}/{array_task_count} will evaluate {len(task_checkpoints)} checkpoints:")
print([checkpoint_epoch_index(p) + 1 for p in task_checkpoints])
assert all_checkpoints, "No numeric Experiment 4 checkpoints found."
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 2. Fixed 50-image evaluation cohort

We deterministically select 50 CelebA records and generate one image from each record's attribute-derived caption. The same 50 real images and captions are reused at every checkpoint. This paired design sharply reduces checkpoint-to-checkpoint variance.
"""))

cells.append(nbf.v4.new_code_cell(r"""IMAGE_SIZE = EXPERIMENT_4_CONFIG["image_size"]
LATENT_SIZE = EXPERIMENT_4_CONFIG["latent_size"]

hf_celeba = load_dataset(
    CELEBA_DATASET_NAME,
    cache_dir=str(DATASET_CACHE_DIR / "huggingface"),
    split="train",
)
eval_transform = T.Compose([
    T.Resize(IMAGE_SIZE, interpolation=T.InterpolationMode.BILINEAR),
    T.CenterCrop(IMAGE_SIZE),
    T.ToTensor(),
])
caption_dataset = CelebAHQWithCaptions(hf_dataset=hf_celeba, transform=None)

# Spread samples across the dataset rather than taking a contiguous block.
index_rng = np.random.default_rng(EVAL_SEED)
eval_indices = np.sort(index_rng.choice(len(hf_celeba), size=NUM_IMAGES, replace=False))

real_images, prompts, attribute_rows = [], [], []
for idx in eval_indices:
    item = hf_celeba[int(idx)]
    image = item["image"].convert("RGB")
    real_images.append(eval_transform(image))
    # Caption creation uses paraphrase/template randomness; reseed per record.
    random.seed(EVAL_SEED + int(idx))
    _, caption, attributes = caption_dataset[int(idx)]
    prompts.append(caption)
    attribute_rows.append({"dataset_index": int(idx), "prompt": caption, **{k: int(v) for k, v in attributes.items()}})

real_images = torch.stack(real_images).contiguous()  # CPU, [0,1]
if array_task_id == 0:
    pd.DataFrame(attribute_rows).to_csv(OUTPUT_DIR / "evaluation_cohort.csv", index=False)

assert real_images.shape == (NUM_IMAGES, 3, IMAGE_SIZE, IMAGE_SIZE)
assert len(prompts) == NUM_IMAGES
print(f"Fixed cohort: {real_images.shape}; unique captions={len(set(prompts))}/{NUM_IMAGES}")
display(pd.DataFrame({"dataset_index": eval_indices[:8], "prompt": prompts[:8]}))
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 3. Load models shared by all checkpoints

The VAE and CLIP model are loaded once. The UNet object is reused, with only its state dictionary replaced for each checkpoint. CLIP provides both the frozen conditioning text encoder and the evaluation embedding space.
"""))

cells.append(nbf.v4.new_code_cell(r"""clip_model = CLIPModel.from_pretrained(
    CLIP_MODEL_NAME, cache_dir=str(DATASET_CACHE_DIR / "huggingface")
).to(device).eval()
clip_model.requires_grad_(False)
tokenizer = CLIPTokenizer.from_pretrained(
    CLIP_MODEL_NAME, cache_dir=str(DATASET_CACHE_DIR / "huggingface")
)
clip_image_processor = CLIPImageProcessor.from_pretrained(
    CLIP_MODEL_NAME, cache_dir=str(DATASET_CACHE_DIR / "huggingface")
)

vae = VAEWrapper().to(device).eval()
vae.requires_grad_(False)
unet = CustomUNet2DConditionModelCelebaLDM().to(device).eval()

lpips_model = lpips.LPIPS(net="alex").to(device).eval()
lpips_model.requires_grad_(False)

@torch.no_grad()
def conditioning_embeddings(batch_prompts):
    conditional = tokenizer(
        list(batch_prompts), padding="max_length", max_length=TOKENIZER_MAX_LENGTH,
        truncation=True, return_tensors="pt",
    ).input_ids.to(device)
    unconditional = tokenizer(
        [""] * len(batch_prompts), padding="max_length", max_length=TOKENIZER_MAX_LENGTH,
        truncation=True, return_tensors="pt",
    ).input_ids.to(device)
    cond_hidden = clip_model.text_model(input_ids=conditional).last_hidden_state
    uncond_hidden = clip_model.text_model(input_ids=unconditional).last_hidden_state
    return torch.cat([uncond_hidden, cond_hidden], dim=0)

# Cache conditioning once; it is identical for all checkpoints.
prompt_embedding_batches = []
for start in range(0, NUM_IMAGES, GENERATION_BATCH_SIZE):
    prompt_embedding_batches.append(conditioning_embeddings(prompts[start:start + GENERATION_BATCH_SIZE]))

print(f"Loaded VAE, CLIP, LPIPS, and UNet; cached {len(prompt_embedding_batches)} prompt batches.")
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 4. Reproducible generation

Every checkpoint sees identical prompts, initial latent noise, and DDPM random-number streams. This is essential: otherwise random seed variation can be larger than the difference between adjacent checkpoints.
"""))

cells.append(nbf.v4.new_code_cell(r"""def load_unet_checkpoint(path: Path):
    # mmap reduces the peak CPU-memory cost of these ~1.2 GB optimizer checkpoints.
    try:
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    except TypeError:  # older PyTorch
        checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict):
        state = checkpoint.get("unet_state_dict", checkpoint.get("model_state_dict", checkpoint.get("state_dict")))
    else:
        state = checkpoint
    if state is None:
        state = checkpoint
    unet.load_state_dict(state, strict=True)
    training_loss = checkpoint.get("loss", np.nan) if isinstance(checkpoint, dict) else np.nan
    del state, checkpoint
    gc.collect()
    unet.eval()
    return float(training_loss) if training_loss is not None else np.nan


@torch.inference_mode()
def generate_50_images():
    outputs = []
    scheduler = DDPMScheduler(
        beta_schedule=INFERENCE_CONFIG["beta_schedule"],
        num_train_timesteps=INFERENCE_CONFIG["num_train_timesteps"],
        timestep_spacing=TIMESTEP_SPACING,
    )
    scheduler.set_timesteps(NUM_INFERENCE_STEPS, device=device)

    for batch_id, start in enumerate(range(0, NUM_IMAGES, GENERATION_BATCH_SIZE)):
        batch_n = min(GENERATION_BATCH_SIZE, NUM_IMAGES - start)
        # Reset per batch at each checkpoint for common random numbers.
        generator = torch.Generator(device=device).manual_seed(EVAL_SEED + 100_000 + batch_id)
        latents = torch.randn(
            (batch_n, 4, LATENT_SIZE, LATENT_SIZE), generator=generator, device=device
        )
        text_embeddings = prompt_embedding_batches[batch_id]

        for t in scheduler.timesteps:
            model_input = torch.cat([latents, latents], dim=0)
            model_input = scheduler.scale_model_input(model_input, t)
            amp_context = torch.autocast("cuda", dtype=torch.float16) if USE_AMP else nullcontext()
            with amp_context:
                predicted_noise = unet(
                    model_input, t, encoder_hidden_states=text_embeddings
                ).sample
            noise_uncond, noise_cond = predicted_noise.float().chunk(2)
            guided_noise = noise_uncond + GUIDANCE_SCALE * (noise_cond - noise_uncond)
            latents = scheduler.step(
                guided_noise, t, latents, generator=generator
            ).prev_sample

        # Decode in float32 for stable VAE output.
        images = (vae.decode(latents.float()) / 2 + 0.5).clamp(0, 1)
        outputs.append(images.cpu())
        del latents, images, text_embeddings

    return torch.cat(outputs, dim=0)
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 5. Metrics

CLIP scores and artifact diagnostics produce one value per generated image, so the notebook reports means and bootstrap confidence intervals. KID, FID, and IS compare sets rather than individual pairs. LPIPS is evaluated on the same fixed set of 200 image pairs at every checkpoint.
"""))

cells.append(nbf.v4.new_code_cell(r"""@torch.inference_mode()
def normalized_clip_features(images, texts=None):
    image_chunks = []
    for start in range(0, len(images), METRIC_BATCH_SIZE):
        pixel_values = clip_image_processor(
            images=[x for x in images[start:start + METRIC_BATCH_SIZE]],
            return_tensors="pt",
        ).pixel_values.to(device)
        feats = clip_model.get_image_features(pixel_values=pixel_values)
        image_chunks.append(F.normalize(feats.float(), dim=-1).cpu())
    image_features = torch.cat(image_chunks)

    if texts is None:
        return image_features
    tokens = tokenizer(
        list(texts), padding=True, truncation=True,
        max_length=tokenizer.model_max_length, return_tensors="pt",
    ).to(device)
    text_features = clip_model.get_text_features(**tokens)
    text_features = F.normalize(text_features.float(), dim=-1).cpu()
    return image_features, text_features


def bootstrap_mean_ci(values, seed=EVAL_SEED, draws=2000):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for i in range(draws):
        means[i] = rng.choice(values, size=len(values), replace=True).mean()
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# Same pair sample for every checkpoint.
all_pairs = np.array(list(itertools.combinations(range(NUM_IMAGES), 2)), dtype=np.int64)
pair_rng = np.random.default_rng(EVAL_SEED)
lpips_pairs = all_pairs[pair_rng.choice(len(all_pairs), size=min(200, len(all_pairs)), replace=False)]

@torch.inference_mode()
def pairwise_lpips(images):
    values = []
    images = images * 2 - 1
    for start in range(0, len(lpips_pairs), METRIC_BATCH_SIZE):
        pairs = lpips_pairs[start:start + METRIC_BATCH_SIZE]
        left = images[pairs[:, 0]].to(device)
        right = images[pairs[:, 1]].to(device)
        values.extend(lpips_model(left, right).flatten().cpu().tolist())
    return np.asarray(values)


def laplacian_energy_per_image(images):
    gray = images.mean(dim=1, keepdim=True)
    kernel = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)
    response = F.conv2d(gray, kernel, padding=1)
    return response.square().mean(dim=(1, 2, 3)).numpy()


@torch.inference_mode()
def compute_metrics(generated, epoch_number):
    generated = generated.float().clamp(0, 1).cpu()

    # Conditional fidelity: paired CLIP similarity and retrieval among 50 captions.
    image_features, text_features = normalized_clip_features(generated, prompts)
    similarity = image_features @ text_features.T
    paired_clip = 100.0 * similarity.diag().numpy()
    clip_mean, clip_lo, clip_hi = bootstrap_mean_ci(paired_clip, seed=EVAL_SEED + epoch_number)
    retrieval_r1 = float((similarity.argmax(dim=1) == torch.arange(NUM_IMAGES)).float().mean())
    positive_rank = (similarity.argsort(dim=1, descending=True) == torch.arange(NUM_IMAGES)[:, None]).nonzero()[:, 1] + 1
    mean_reciprocal_rank = float((1.0 / positive_rank.float()).mean())

    # Distribution metrics. normalize=True accepts float RGB tensors in [0,1].
    torch.manual_seed(EVAL_SEED)
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    fid.update(real_images.to(device), real=True)
    fid.update(generated.to(device), real=False)
    fid50 = float(fid.compute().cpu())
    del fid

    torch.manual_seed(EVAL_SEED)
    kid = KernelInceptionDistance(
        feature=2048, subsets=50, subset_size=min(25, NUM_IMAGES), normalize=True
    ).to(device)
    kid.update(real_images.to(device), real=True)
    kid.update(generated.to(device), real=False)
    kid_mean, kid_std = [float(x.cpu()) for x in kid.compute()]
    del kid

    inception = InceptionScore(normalize=True, splits=5).to(device)
    inception.update(generated.to(device))
    is_mean, is_std = [float(x.cpu()) for x in inception.compute()]
    del inception

    diversity_values = pairwise_lpips(generated)
    lpips_mean, lpips_lo, lpips_hi = bootstrap_mean_ci(diversity_values, seed=EVAL_SEED + epoch_number)
    laplacian_values = laplacian_energy_per_image(generated)
    lap_mean, lap_lo, lap_hi = bootstrap_mean_ci(laplacian_values, seed=EVAL_SEED + epoch_number)
    clipped = ((generated < 0.01) | (generated > 0.99)).float().mean(dim=(1, 2, 3)).numpy()
    clipped_mean, clipped_lo, clipped_hi = bootstrap_mean_ci(clipped, seed=EVAL_SEED + epoch_number)

    summary = {
        "clip_score_mean": clip_mean, "clip_score_ci_low": clip_lo, "clip_score_ci_high": clip_hi,
        "clip_r_precision_at_1": retrieval_r1, "clip_mean_reciprocal_rank": mean_reciprocal_rank,
        "kid_mean": kid_mean, "kid_std": kid_std,
        "fid_50_exploratory": fid50,
        "inception_score_mean": is_mean, "inception_score_std": is_std,
        "lpips_diversity_mean": lpips_mean, "lpips_diversity_ci_low": lpips_lo, "lpips_diversity_ci_high": lpips_hi,
        "laplacian_energy_mean": lap_mean, "laplacian_energy_ci_low": lap_lo, "laplacian_energy_ci_high": lap_hi,
        "clipped_pixel_fraction_mean": clipped_mean, "clipped_pixel_fraction_ci_low": clipped_lo, "clipped_pixel_fraction_ci_high": clipped_hi,
    }
    per_image = pd.DataFrame({
        "sample_id": np.arange(NUM_IMAGES), "dataset_index": eval_indices,
        "prompt": prompts, "clip_score": paired_clip,
        "laplacian_energy": laplacian_values, "clipped_pixel_fraction": clipped,
    })
    return summary, per_image
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 6. Evaluate this task's checkpoints

One JSON summary, one per-image CSV, and one montage are written per checkpoint. A JSON file is the completion marker. Deleting that JSON causes a checkpoint to be recomputed on the next run.
"""))

cells.append(nbf.v4.new_code_cell(r"""def atomic_json_dump(payload, path: Path):
    temp = path.with_suffix(path.suffix + f".task{array_task_id}.tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True))
    temp.replace(path)


if device.type != "cuda":
    raise RuntimeError(
        "Evaluation requires a CUDA GPU. This local CPU-only session is suitable for setup inspection only; "
        "run the notebook through the documented SLURM job on a GPU node."
    )

for checkpoint_path in tqdm(task_checkpoints, desc="Checkpoints"):
    epoch_index = checkpoint_epoch_index(checkpoint_path)
    epoch_number = epoch_index + 1
    result_path = RESULTS_DIR / f"epoch_{epoch_number:04d}.json"
    per_image_path = RESULTS_DIR / f"epoch_{epoch_number:04d}_per_image.csv"
    montage_path = MONTAGE_DIR / f"epoch_{epoch_number:04d}.png"

    if result_path.exists() and not FORCE_RECOMPUTE:
        print(f"Epoch {epoch_number}: already complete; skipping")
        continue

    started = time.time()
    print(f"\nEpoch {epoch_number}: loading {checkpoint_path.name}")
    training_loss = load_unet_checkpoint(checkpoint_path)
    torch.cuda.empty_cache()

    generated = generate_50_images()
    assert generated.shape == real_images.shape
    metrics, per_image = compute_metrics(generated, epoch_number)

    # Always retain a compact qualitative record with fixed ordering.
    grid = make_grid(generated[:25], nrow=5, padding=2)
    save_image(grid, montage_path)
    if SAVE_ALL_IMAGES:
        checkpoint_image_dir = IMAGE_DIR / f"epoch_{epoch_number:04d}"
        checkpoint_image_dir.mkdir(parents=True, exist_ok=True)
        for i, image in enumerate(generated):
            save_image(image, checkpoint_image_dir / f"sample_{i:03d}.png")

    per_image.insert(0, "epoch", epoch_number)
    per_image.to_csv(per_image_path, index=False)
    payload = {
        "epoch": epoch_number,
        "epoch_index_in_checkpoint": epoch_index,
        "checkpoint": str(checkpoint_path),
        "training_loss": training_loss,
        "num_images": NUM_IMAGES,
        "num_inference_steps": NUM_INFERENCE_STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "timestep_spacing": TIMESTEP_SPACING,
        "eval_seed": EVAL_SEED,
        "elapsed_seconds": time.time() - started,
        **metrics,
    }
    atomic_json_dump(payload, result_path)
    print(pd.Series(payload).drop(labels=["checkpoint"]).to_string())

    del generated, grid, metrics, per_image
    gc.collect()
    torch.cuda.empty_cache()
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 7. Aggregate completed jobs and produce presentation graphs

Run these cells after the array finishes. They are also safe during a partial run; the CSV and plots simply contain the checkpoints completed so far.
"""))

cells.append(nbf.v4.new_code_cell(r"""records = []
for result_path in sorted(RESULTS_DIR.glob("epoch_*.json")):
    records.append(json.loads(result_path.read_text()))
results = pd.DataFrame(records).sort_values("epoch").reset_index(drop=True)
if results.empty:
    raise RuntimeError("No completed checkpoint JSON files found.")

aggregation_tag = "all" if array_task_count == 1 else f"task_{array_task_id:03d}"
results.to_csv(OUTPUT_DIR / f"checkpoint_metrics_{aggregation_tag}.csv", index=False)
display(results.round(4))
print(f"Aggregated {len(results)}/{len(all_checkpoints)} checkpoints")
"""))

cells.append(nbf.v4.new_code_cell(r"""sns.set_theme(style="whitegrid", context="talk")
fig, axes = plt.subplots(2, 3, figsize=(19, 11), constrained_layout=True)

panels = [
    ("clip_score_mean", "CLIP text–image alignment", "Higher is better"),
    ("clip_r_precision_at_1", "CLIP R-Precision@1", "Higher is better"),
    ("kid_mean", "KID-50", "Lower is better"),
    ("fid_50_exploratory", "FID-50 (exploratory)", "Lower is better"),
    ("lpips_diversity_mean", "Pairwise LPIPS diversity", "Collapse if too low"),
    ("inception_score_mean", "Inception Score", "Higher is better"),
]
for ax, (column, title, direction) in zip(axes.flat, panels):
    ax.plot(results["epoch"], results[column], marker="o", markersize=3, linewidth=1.8)
    ax.set(title=title, xlabel="Training epoch", ylabel=column.replace("_", " "))
    ax.text(0.02, 0.96, direction, transform=ax.transAxes, va="top", fontsize=10)

fig.suptitle(
    f"Experiment 4 checkpoint evaluation — {NUM_IMAGES} fixed samples/checkpoint",
    fontsize=20, fontweight="bold",
)
overview_path = OUTPUT_DIR / f"checkpoint_metrics_overview_{aggregation_tag}.png"
fig.savefig(overview_path, dpi=220, bbox_inches="tight")
plt.show()
print(f"Saved {overview_path}")
"""))

cells.append(nbf.v4.new_code_cell(r"""# A compact slide-ready trade-off plot: semantic alignment versus distribution fit.
fig, ax = plt.subplots(figsize=(10, 7))
scatter = ax.scatter(
    results["fid_50_exploratory"], results["clip_score_mean"],
    c=results["epoch"], cmap="viridis", s=60, edgecolor="black", linewidth=0.3,
)
ax.set_xlabel("FID-50 (exploratory; lower is better)")
ax.set_ylabel("Mean CLIP score (higher is better)")
ax.set_title("Checkpoint trade-off: realism vs prompt alignment")
cbar = fig.colorbar(scatter, ax=ax)
cbar.set_label("Training epoch")

# Label the strongest few checkpoints by a transparent rank-sum criterion.
rank_score = results["fid_50_exploratory"].rank(ascending=True) + results["clip_score_mean"].rank(ascending=False)
for idx in rank_score.nsmallest(min(5, len(results))).index:
    row = results.loc[idx]
    ax.annotate(f"e{int(row.epoch)}", (row.fid_50_exploratory, row.clip_score_mean), xytext=(5, 5), textcoords="offset points", fontsize=9)

pareto_path = OUTPUT_DIR / f"checkpoint_clip_vs_fid_{aggregation_tag}.png"
fig.savefig(pareto_path, dpi=220, bbox_inches="tight")
plt.show()
print(f"Saved {pareto_path}")
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## How to present the results

Use the six-panel checkpoint curve as the main quantitative figure and show fixed montages for three checkpoints: early, best quantitative trade-off, and final. This tells a stronger story than reporting one FID number.

Recommended claims:

- “Every checkpoint was evaluated under a paired, fixed-noise protocol with 50 generated samples.”
- “Conditional fidelity was measured by CLIP score and prompt retrieval; distribution fit by KID and exploratory FID-50; diversity by LPIPS.”
- “We selected the checkpoint from the joint quality–alignment trend, not from training loss alone.”

Do **not** claim that FID-50 is a stable estimate of the true population FID, that CLIP proves every facial attribute is correct, or that LPIPS alone proves useful diversity. The most convincing follow-up is to reevaluate the 3–5 best checkpoints with at least 1,000 generated images and a genuinely held-out CelebA reference split. An external CelebA attribute classifier would then add per-attribute precision/recall and make conditional control much more directly measurable.

One further caveat: CLIP supplies the model's text conditioning and also supplies the alignment metric. Its vision encoder was not trained with this diffusion model, but CLIPScore is still not a fully independent evaluator. Present it together with KID/FID, diversity, fixed qualitative panels, and—if available later—an independently trained CelebA attribute classifier.
"""))

nb["cells"] = cells
nbf.write(nb, OUTPUT)
print(f"Wrote {OUTPUT}")
