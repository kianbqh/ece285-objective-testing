# Practical Objective Testing for VAE and Diffusion Training

[Course report (PDF)](report.pdf) · [Presentation (PDF)](slides.pdf)

The [HTML report](report.html) and [seven-slide HTML presentation](slides.html) are editable locally. Download the folder and open either file in a browser. Use the arrow keys or the on-screen controls in presentation mode. The PDFs include the figures and work offline.

## Where each result comes from

| Report item | Inputs and display choices |
|---|---|
| Figure 1, local error coverage | [Main E1 probe CSV](../../phase2/results/e1/e1_cuda_01/e1.csv). A flag requires the same error type to fail on both local implementations at seeds 17, 29 and 43. A gap is a distinct verdict. |
| Figure 2, VAE inputs, reconstructions and prior samples | [MLP VAE image grids](../../phase2/results/e3/e3_cpu_01/images). The panels use the first eight fixed test images and the corresponding posterior-mean reconstructions, plus the first eight prior samples. Both versions use training seed 17. Summary ranges come from [all 33 records](../../phase2/results/e3/e3_cpu_01/e3_runs.json) and [classifier-feature FD by seed](../../phase2/results/followup/followup_01/a5a_a6_gmm_fid.json). [ConvVAE comparison](../../phase2/results/followup/round2_01/convb_gmm_fid/a5a_a6_gmm_fid.md). |
| Figure 3, DDPM target bias | [MNIST DDPM per-run records](../../phase2/results/e3d/e3d_01/runs.jsonl). The plots use each EMA model’s last held-out noise MSE and its FD on 10,000 samples. The images show the first eight saved DDIM samples at seed 17 for each offset. [Original image grids](../../phase2/results/e3d/e3d_01/images). |
| Table 1, external implementation tests | [Audited external results](../../phase2/results/e2/external_20261123/audited_table.md), [row-level summaries](../../phase2/results/e2/external_20261123/audited_results.json), [AI-assisted protocol](../../phase2/e2/AI_ASSISTED_PROTOCOL.md). All 110 planned probes are accounted for. Direct-reference flags include one non-trainable detached prediction. Primary and secondary fixed-input tolerances are shown separately. |

The local coverage and training figures use archived results from revision `ff5039e`. Their generator reads tracked CSV, JSON, JSONL and PNG files. Run `python outputs/final/build_figures.py` with Matplotlib, NumPy and Pillow to regenerate the four PNG panels. The external table is ordinary editable HTML in both deliverables.

For PDF export, print the HTML files in a Chromium browser with background graphics enabled, CSS page size, and no browser headers or footers. The report uses A4 portrait and the slides use 16:9 landscape. Alternatively, install Playwright for Node.js with its Chromium browser and run `node outputs/final/export_pdf.cjs`. To use an existing Chromium installation, set `CHROMIUM_EXECUTABLE_PATH` to its executable.

The [repository guide](../../README.md) contains experiment and demo entry points.
