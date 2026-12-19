"""Recompute FID per guidance scale from the already-generated image sets."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "experiment_2"
GUIDANCE_SCALES = [0, 1, 5, 10, 20, 50]


import subprocess
import shutil
import tempfile


def flatten_dir(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.rglob("*.png"):
        shutil.copy2(f, dst / f.name)


def compute_fid(real: Path, gen: Path) -> float:
    with tempfile.TemporaryDirectory() as td:
        flat_real = Path(td) / "real"
        flat_gen = Path(td) / "gen"
        flatten_dir(real, flat_real)
        flatten_dir(gen, flat_gen)
        r = subprocess.run(
            [sys.executable, "-m", "pytorch_fid", str(flat_real), str(flat_gen),
             "--device", "cuda"],
            capture_output=True, text=True)
    if r.returncode != 0:
        print("FID error:", r.stderr[-300:], flush=True)
        return float("nan")
    return float(r.stdout.strip().split()[-1])


import subprocess

fid_scores = {}
for g in GUIDANCE_SCALES:
    fid = compute_fid(OUT / "fid_real", OUT / "generated" / f"guidance_{g}")
    fid_scores[str(g)] = fid
    print(f"FID w={g}: {fid:.2f}", flush=True)

# merge into the existing results file (keeps grids timing etc.)
results_path = OUT / "fid_results_local.json"
results = json.loads(results_path.read_text()) if results_path.exists() else {}
results["fid_scores"] = fid_scores
results["best_guidance"] = min((v, k) for k, v in fid_scores.items())[1]
results_path.write_text(json.dumps(results, indent=2))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

valid = {k: v for k, v in fid_scores.items() if v == v}
ks = sorted(valid, key=int)
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(ks, [valid[k] for k in ks], "b-o", linewidth=2, markersize=8)
bk = min(valid, key=valid.get)
ax.scatter([bk], [valid[bk]], color="red", s=200, zorder=5,
           label=f"Best: w={bk}, FID={valid[bk]:.2f}")
ax.set_xlabel("Guidance Scale (w)")
ax.set_ylabel("FID (lower is better)")
ax.set_title("CIFAR-10 FID vs Guidance Scale (pytorch-fid, Inception-V3)")
ax.legend()
ax.grid(alpha=0.3)
fig.savefig(OUT / "fid_vs_guidance_local.png", dpi=150, bbox_inches="tight")
print("BEST:", results["best_guidance"], flush=True)
