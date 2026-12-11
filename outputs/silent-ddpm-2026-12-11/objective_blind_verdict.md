# Blind verdict on the training objective

I predict **A is the faulty historical implementation and B is the repaired implementation**. I made this prediction after measuring the native loss and its gradient, before seeing model-training results, generated samples, the release key, either historical source body, or the author's explanation. The specimen handler provided an interface that listed the three supported targets and exposed the Min-SNR switch. These probes localize the problem within that declared search space.

Both implementations delivered the predicted noisy input and timestep exactly to the fixed network. Both gave zero loss at the constructed true target in all 72 cases per implementation. The measured uniform shift of the minimum was below 3.1e-9 in magnitude. On both fixtures at all six timesteps, with Min-SNR off, both implementations matched the reference weighting, nonuniform residual loss and full output gradient.

With Min-SNR on, B matched the reference weight and the full gradient in all 36 cases, and A disagreed in all 36. A's observed nonzero-residual weights fit a **lower bound** `max(SNR,5)` in the common numerator of the three parameterizations, with largest relative difference from this model below 1.9e-7. B's measurements fit the intended **upper bound** `min(SNR,5)`. For direct clean-image prediction the numerator is the actual MSE weight. At timestep 0, A/B were 1583.079/5. At timestep 90, A/B were 5/0.019934. The underlying signal and noise values are common to both labels.

The predicted effect is a different allocation of gradient across noise levels when the option is active. None of these loss probes alone demonstrates that the generated images deteriorate. The sample-quality measurement, the frozen-predictor sampler control, and source verification are separate observations.

Primary evidence: `objective_A_l2.json` and `objective_B_l2.json`. The two files without `_l2` used the historical default loss metric, so the L2 calibration cannot be applied to them. All numerical claims above use the explicit L2 run.
