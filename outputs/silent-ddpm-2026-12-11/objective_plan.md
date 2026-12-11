# Anonymous objective probes

Run the same native loss entry for each label, with the network output supplied
by a probe. No candidate source, author history, or generation results are read.
Use the public cosine schedule, 100 time steps, synthetic 8×8 grayscale inputs
and fixed known noise. Every probe is on CPU. Seeds 71 and 817 are independent
replications. Timesteps 0, 8, 20, 40, 65, 90 span differing SNR, including
values above and below gamma=5. Include epsilon, clean-image and velocity targets,
with minimum-SNR weighting enabled and disabled.

For cumulative signal retention alpha_bar, set a=sqrt(alpha_bar), s=sqrt(1-alpha_bar),
and SNR=alpha_bar/(1-alpha_bar). Compare the native denoiser input with a*x0+s*eps.
Targets are eps, x0 and a*eps-s*x0. An ideal reported target should give zero loss.
Measure loss at target+0.20 and along target +/-0.05, and compare a spatial residual
and its output gradient against the independent formula. Per-time weights on a unit
epsilon-MSE basis are 1, SNR and SNR/(SNR+1) for epsilon, clean-image and velocity,
respectively. Standard Min-SNR applies a multiplier min(SNR,5)/SNR to these weights.
The on/off ratio is also reported directly so discrepancies in baseline convention
remain distinguishable from incorrect clipping. Compare the loss and gradient against
these hypotheses, retain actual weights and raw values, and do not treat train-loss
value alone as evidence of altered generation quality. Use atol=2e-5, rtol=5e-4
for float32-derived values. Hash the probe and this plan with each result.

Before obtaining any comparison, set the native loss_type explicitly to l2.
Use objective_A_l2.json and objective_B_l2.json as the primary measurements.
Any output from the earlier invocation without that argument is exploratory.
