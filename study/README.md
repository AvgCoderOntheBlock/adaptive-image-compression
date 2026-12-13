# Compression study

The cohort includes 267 photographs, 100 illustrations, 67 screenshots and 66 documents. It was sampled within category and partition using a seeded order. Related images share a family identifier. No family spans two partitions. Templates can share visual elements even across families, so generalization to unfamiliar content remains an open question.

| Split | Images | Families | Measurements |
| --- | ---: | ---: | ---: |
| Training | 350 | 254 | 12,950 |
| Validation | 75 | 58 | 2,775 |
| Testing | 75 | 58 | 2,775 |

Photographs come from [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) by Agustsson and Timofte. Illustrations include [OpenMoji](https://openmoji.org/) by its contributors (CC BY-SA 4.0) and generated vector designs. Screenshots include [VS Code documentation](https://github.com/microsoft/vscode-docs) by Microsoft (CC BY 3.0 US, trademarks excluded) and rendered interfaces. Documents are synthetic. This repository supplies numerical descriptors and measurements only. It does not redistribute the source collection or regenerate raw images.

## Measurements

Each processed RGB reference was encoded at JPEG and WebP quality 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90 and 95. AVIF omits 25 and 90. The 37 rows per image are correlated. The response variables are Gaussian luminance SSIM and natural log bits per pixel. Measurements include PSNR, LPIPS and median encoding and decoding times over three repetitions. The model consumes 20 descriptors excluding geometry plus three codec indicators and quality.

## Reproduce the analysis from the tables

Activate the environment described in the top-level README.

```bash
python -m pip install -r study/requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python src/experiment.py
```

The experiment writes to outputs/ with a versioned local cache. Only load caches created by your own runs. It tunes random forests, histogram gradient boosting and an MLP using five grouped training folds. It compares fixed settings, AVIF-only and multi-codec learned selectors and exhaustive search. Validation selects the minimum aggregate verified bytes at SSIM 0.95 among six learned policies. Testing follows selection. The model is never updated on test images. Numerical differences across environments can change rankings. This replay excludes live reruns, which require the original pixels.

## Recorded outcomes

The MLP with access to all three codecs was selected on validation. On the test split, it produced 5,530,609 bytes compared with 7,875,026 for verified fixed AVIF Q70. The family bootstrap interval for savings was 21.23% to 38.95% over 5,000 resamples. Paired Wilcoxon tests use family byte differences with Holm adjustment. The selected system met the target on 55 of 75 first attempts and all 75 final outputs, including one PNG. Its median live latency was 720 ms vs 707 ms. The AVIF-only histogram boosting model had the smallest observed learned test total, 4,731,524 bytes. The test results do not establish a general advantage for multi-codec selection.

The results/ tables record the original run. The selection record identifies the training artifact before conversion into the portable array format. Timings depend on the machine. Compare aggregate bytes under a shared minimum quality constraint rather than assuming identical mean quality.
