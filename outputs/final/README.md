# Practical Objective Testing for VAE and Diffusion Training

[Final course paper (PDF)](../../report/final_report.pdf) · [Original six-page report (PDF)](report.pdf) · [Eight-minute presentation (PDF)](slides.pdf)

The [six-page HTML report](report.html) and [HTML presentation](slides.html) are editable locally. Download the folder and open either file in a browser. Use the arrow keys or the on-screen controls. The presentation has eight main slides and one backup. The PDFs include their figures and work offline.

## Eight-minute presentation

| Main slides | Speaking time | Point to explain |
|---|---:|---|
| 1–2 | 1 min 40 sec | Start with a loss that appears well behaved. Show how the encoder gradient should change when β changes. |
| 3–4 | 1 min 40 sec | Compare local coverage, then distinguish reconstructing an input digit from generating one from the prior. |
| 5–6 | 2 min 55 sec | Show how the target bias changes generated digits. Estimate that bias with three scalar losses, then intervene in the sampler. Contrast the per-step correction with matching the mean brightness of the final images. |
| 7–8 | 1 min 45 sec | Describe what transferred to library code and when a probe has insufficient signal. |

The ninth slide is a backup for questions about repairing code after a fault is detected.

## Where each result comes from

| Report item | Inputs and display choices |
|---|---|
| Figure 1, local error coverage | [Main E1 probe CSV](../../phase2/results/e1/e1_cuda_01/e1.csv). A flag requires the same error type to fail on both local implementations at seeds 17, 29 and 43. A gap is a distinct verdict. |
| Figure 2, VAE inputs, reconstructions and prior samples | [MLP VAE image grids](../../phase2/results/e3/e3_cpu_01/images). The panels use the first eight fixed test images and the corresponding posterior-mean reconstructions, plus the first eight prior samples. Both versions use training seed 17. Summary ranges come from [all 33 records](../../phase2/results/e3/e3_cpu_01/e3_runs.json) and [classifier-feature FD by seed](../../phase2/results/followup/followup_01/a5a_a6_gmm_fid.json). [ConvVAE comparison](../../phase2/results/followup/round2_01/convb_gmm_fid/a5a_a6_gmm_fid.md). |
| Figure 3, DDPM target bias | [MNIST DDPM per-run records](../../phase2/results/e3d/e3d_01/runs.jsonl). The plots use each EMA model’s last held-out noise MSE and its FD on 10,000 samples. The images show the first eight saved DDIM samples at seed 17 for each offset. [Original image grids](../../phase2/results/e3d/e3d_01/images). |
| Figure 4, identifying and subtracting the measured offset | [Anonymous estimates](../../phase2/results/extensions/challenge/revealed.json), [upstream scalar comparisons](../../phase2/results/extensions/diagnostic/upstream.md), [per-seed sampling results](../../phase2/results/extensions/sampling/paired.csv). The plot uses the three training seeds, two doses, a shared clean reference for each seed, and five displayed arms per dose. [Known-offset controls and teacher-forced evaluation](../../phase2/results/extensions/sampling/report.md). |
| Table 1, external implementation tests | [Audited external results](../../phase2/results/e2/external_20261123/audited_table.md), [row-level summaries](../../phase2/results/e2/external_20261123/audited_results.json), [AI-assisted protocol](../../phase2/e2/AI_ASSISTED_PROTOCOL.md). All 110 planned probes are accounted for. Direct-reference flags include one non-trainable detached prediction. Primary and secondary fixed-input tolerances are shown separately. |
| Appendix, masked repair evaluation | [Generated programs](../../phase2/results/extensions/repair/report.md) and [runnable controlled cases](../../phase2/results/extensions/repair/controlled/report.md) have separate denominators. Rows compare one matched revision under increasingly detailed feedback. Each cohort retains failed initial responses and corrections. |

The local coverage and training figures use archived results from revision `ff5039e`. The recovery figure uses the new per-arm records. Run `python outputs/final/build_figures.py` with Matplotlib, NumPy and Pillow to regenerate all five PNG panels. The result tables are ordinary editable HTML in both deliverables.

For PDF export, print the HTML files in a Chromium browser with background graphics enabled, CSS page size, and no browser headers or footers. The report uses A4 portrait and the slides use 16:9 landscape. Alternatively, install Playwright for Node.js with its Chromium browser and run `node outputs/final/export_pdf.cjs`. The exporter checks local evidence paths and footer clearance. Its PDF links for the extension results point to evidence commit `f833cab3ac7b1f254af9b5be92c07cb246495c03`. To use an existing Chromium installation, set `CHROMIUM_EXECUTABLE_PATH` to its executable.

The [repository guide](../../README.md) contains experiment and demo entry points.
