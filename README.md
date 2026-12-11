# Practical Objective Testing for VAE and Diffusion Training

*ECE285 · Deep Generative Models*　 [Final paper](report/final_report.pdf)　/　[Eight-minute presentation](outputs/final/slides.pdf)　/　[Code and reproduction](docs/reproduction.md)

Show the two VAEs below the same handwritten digit, and both can draw it back. What happens if we take the original image away and let them write a few digits on their own?

![Paired experiment on MNIST handwritten digits. Both VAEs reconstruct their inputs; when sampling from the same standard normal prior, the version without the KL term generates texture.](docs/readme/vae-cover.png)

Both rows in the left column read "6, 1, 2, 7". Without the KL loss, the encoder can still find a position for each image that is good enough to rebuild it, and both versions have a reconstruction error of about 108. The right column instead draws positions from a standard normal distribution. For the bottom model, these positions land where the decoder has never been, and the digits turn into gray smudges. [VAE experiment record](phase2/results/e3/e3_cpu_01/e3_report.md)

## Starting from the same noise

Diffusion models can fool us in a similar way. If we replace the correct noise label `ε` with `ε + 0.01`, both models have a validation error of about **0.021**, but the feature distance of the generated digits rises from **21–26** to **52–65**. Increasing the offset to **+0.03** lets us see directly how it changes the strokes. [Four groups of samples at the smaller offset](docs/readme/ddpm-offset.png)

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/readme/denoising-still.png">
  <img src="docs/readme/denoising.gif" alt="The same batch of noise going through 100 DDIM denoising steps. Compares the normal model, the model with a +0.03 target offset, and the same model with the measured offset subtracted at every step.">
</picture>

Digits in the same position across the three columns start from the same noise. The right column keeps all the weights of the middle model and only subtracts one number from the predicted noise at each step. That number can be read out of the training code: give the squared loss three trial predictions, and the minimum of the parabola tells us how far off the target is. [Last frame of the animation](docs/readme/denoising-still.png) · [Three-point estimation experiment](phase2/results/extensions/challenge/summary.md)

**If the images are just too bright, is it enough to darken them at the end?** We adjusted the average brightness of the finished images to match the normal model. At +0.03, the feature distance actually got worse on all three seeds. Subtracting the measured noise offset at every step brought all three seeds back into the normal model's range.

![MNIST feature distance over three training seeds, lower is better. With a +0.03 offset it is 189–225, after matching final brightness 274–346, and after per-step correction it returns to 21–25.](docs/readme/sampling-distance.png)

FD measures the difference between the distributions of real and generated digits in the feature space of the same MNIST classifier. Each condition generates 10,000 images, and the three observations in the plot correspond to three paired training seeds. [Per-seed data](phase2/results/extensions/sampling/paired.csv) · [All sampling comparisons](phase2/results/extensions/sampling/report.md)

## A sampler that lost the digits

Two historical versions of a DDPM produced identical training losses and final weights on a known mixture. On a separate MNIST test, switching only the sampler turned the same denoiser's predictions into digits or speckle. The last denoising step exposed the difference: the older sampler put almost all its weight on the noisy input when it should have returned the estimated clean image. We recorded that diagnosis before opening the author's patch. [All paired samples and both blind studies](outputs/silent-ddpm-2026-12-11/README.md) · [Clean implementation check](outputs/blind-ddpm-2026-12-05/README.md) · [Historical KL failure](outputs/real-ddpm-pair-2026-12-05/README.md)

## Can we catch it before training?

We planted eight kinds of errors in the VAE and DDPM. Numerical gradient checks catch **2/8**: even when the code writes the wrong formula, it can still differentiate that wrong formula correctly. Checking the gradient relations the objective should satisfy catches **6/8**; the constant offset that is always left over cancels out exactly when two gradients are compared. Writing the declared formula independently and comparing both the loss value and the parameter gradients catches **8/8** on this set of probes. [Which check caught each of the eight errors](phase2/results/followup/followup_01/a1_ablation.md)

On pinned versions of Pythae and lucidrains, the independent formula also detected all eight planted errors, and all 30 correct controls passed. The property tests ran into one practical limit: lucidrains stores its noise schedule coefficients in float32, so under the strict input tolerance they could not reach a verdict. [Cross-library results](phase2/results/e2/external_20261123/audited_table.md)

The one line below recomputes the offsets from the archive, checks the sampling scores, and re-audits the scoring of the code repair experiment. It needs only the Python standard library.

```sh
python phase2/extensions/audit_extensions.py
```

[Full reproduction guide and experiment archive](docs/reproduction.md) · [Records from the first GPU experiment](outputs/candidate2_week1_results_2026-10-21.md)
