# DDPM timestep-schedule mismatch — speaker notes

## Slide 1 — what is actually happening

“The left-to-right sweep looks like one sample goes from noise, to a good image, and then back to noise. That interpretation is wrong. Every column is a separate generation. The notebook creates fresh Gaussian latents, calls `set_timesteps(N)`, and runs that newly constructed grid down to timestep zero.

With Diffusers’ default `leading` spacing, the first timestep is `(N−1) floor(1000/N)`. Because of the integer floor, the start is not monotonic in the requested number of steps. At 250 steps the model starts at timestep 996, which is compatible with pure noise. At 350 it starts at 698 and completely skips timesteps 999 through 699.

Training says that a sample labeled timestep 698 should contain about 20.4% signal power: `x_698 = 0.452 x_0 + 0.892 epsilon`. Inference instead supplies pure epsilon, with zero signal. The first UNet query is therefore off-distribution. The model does not literally switch to forward diffusion; the reverse trajectory starts from the wrong marginal and fails to form an image.”

## Slide 2 — experimental evidence and fix

“Experiment 3 holds the prompt, guidance scale, and initial seed fixed. The degradation appears at 300 steps and all six styles collapse at 350. The small-batch FID rises from 274 at 250 steps to 487 at 350 as the first timestep falls from 996 to 698. This supports the scheduler explanation; the schedule equation itself proves the mismatch.

The decisive causal check is a same-seed A/B at 350 steps: default `leading` spacing versus `linspace`, `trailing`, or a custom grid that begins at timestep 999. Keep both the initial latent and the random generator used by stochastic DDPM steps fixed. If the corrected grid recovers, the mismatch is isolated.

In an LDM, exactly the same argument applies to the noisy VAE latent `z_t`; decoding happens only after the scheduler has completed.”

## Accuracy note

Do not use `inference_steps_demonstration.ipynb` as evidence that a normal DDPM naturally re-noises after 50 steps. That notebook explicitly adds `torch.randn_like(...)` after the valid chain. It is a controlled forward-noising illustration, not continued inference. A valid scheduler stops at `t=0`.
