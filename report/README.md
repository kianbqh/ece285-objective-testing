# Practical Objective Testing for VAE and Diffusion Training

**Yucheng Lin and Qihan Bao · ECE 285, UC San Diego.** The final paper covers the eight-error catalog, cross-library checks, paired VAE and DDPM training, and blinded tests of historical DDPM revisions. [Read the PDF](final_report.pdf)

| Pages in the PDF | Contents |
| --- | --- |
| 1–8 | Main text, including the eight-error comparison, two-way target-bias intervention and historical DDPM diagnoses |
| 9–10 | References |
| 11–23 | Proofs, ablations, repair results, protocols and historical source comparisons |

## Build the paper

The source uses the included NeurIPS style file and an inline bibliography. From this directory, run Tectonic 0.17.0 or a compatible XeLaTeX installation. Tectonic acquires its TeX support files on the first build.

```sh
tectonic --untrusted main.tex
```

The command writes `main.pdf`. The committed release is named `final_report.pdf`. The paper can also be edited in Overleaf by uploading the contents of this directory and selecting `main.tex` as the main document.

To rebuild the Min-SNR figure from the archived timestep weights and paired generation scores, run `python figures/build_min_snr_figure.py` from this directory with Matplotlib installed.

## Experiment records

- The [paired sampling records](../phase2/results/extensions/sampling/report.md) give the clean, induced-bias and corrected FD for each dose and the prediction shifts on fixed validation inputs.
- The original VAE and DDPM checks, images and training runs are indexed in the [figure and data guide](../outputs/final/README.md).
- The [independent implementation check](../outputs/blind-ddpm-2026-12-05/README.md) and [historical KL failure](../outputs/real-ddpm-pair-2026-12-05/README.md) include the blind diagnoses and source reviews.
- The [two silent DDPM cases](../outputs/silent-ddpm-2026-12-11/README.md) include the matched training traces, frozen-checkpoint samples, per-seed scores and author patches. To verify the archived measurements and identities, run `python ../outputs/silent-ddpm-2026-12-11/verify_archive.py`.
