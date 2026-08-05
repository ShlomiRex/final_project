# DDPM timestep-schedule mismatch slides

This folder contains a standalone two-slide PowerPoint and a matching two-page LaTeX/Beamer PDF explaining the scheduler artifact observed in Experiments 1 and 3.

## Build

Use the project’s notebook environment so `Pillow`, `matplotlib`, and `python-pptx` are available:

```bash
MPLCONFIGDIR=/tmp/ddpm-slide-mpl \
  python build_assets.py

python build_slides.py

pdflatex -interaction=nonstopmode ddpm_timestep_schedule_mismatch.tex
pdflatex -interaction=nonstopmode ddpm_timestep_schedule_mismatch.tex
```

## Scientific scope

- Experiment 1 is used to visualize the mismatch between pure-noise initialization and the signal-bearing marginal expected at `t=698`.
- Experiment 3 provides the genuine independent-run step sweep and the saved FID values.
- The old “50 steps then noise again” MNIST notebook is intentionally excluded as causal evidence because it explicitly injects random noise after step 50.
- The strict causal attribution still benefits from the proposed same-seed `leading` versus `linspace` A/B at 350 steps.

Primary references:

- Hugging Face Diffusers scheduler spacing documentation: <https://huggingface.co/docs/diffusers/en/using-diffusers/schedulers>
- Lin et al., *Common Diffusion Noise Schedules and Sample Steps are Flawed*: <https://arxiv.org/abs/2305.08891>
- Ho et al., *Denoising Diffusion Probabilistic Models*: <https://arxiv.org/abs/2006.11239>
