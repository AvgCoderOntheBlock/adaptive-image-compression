# Image Lab — Content-aware image compression

A browser interface and a 500-image study of quality-constrained compression. A multilayer perceptron predicts luminance SSIM and log bits per pixel for 37 JPEG, WebP and AVIF configurations. The encoder verifies the actual output before returning it.

## Run locally

Ubuntu and Python 3.12 were used for the study. From the repository root, install the CPU build of PyTorch and the remaining dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
bash run.sh
```

Open [localhost:8765](http://localhost:8765). Use the built-in landscape or drop a still image onto the page. Choose a minimum SSIM, compress, and drag the divider to compare. Expand the attempt history to see what the encoder tried. The download contains the actual encoded bytes. Stop the server with Ctrl+C. Use `bash run.sh --port 8766` if the default port is busy.

The server binds to loopback for a single-user local demonstration. It processes images in memory. No cloud services, external assets, API keys or GPU are required. Do not expose it to a public network.

## Interpreting the output

- JPEG, PNG, WebP and AVIF still images up to 20 MB and 25 MP. Orientation is applied, transparency is flattened onto white, and the longest side is limited to 1,024 pixels. Both sides must retain at least 11 pixels. Metadata is removed.
- Choose 0.90, 0.95 (default), or 0.98. SSIM is measured on luminance against the prepared reference. It does not guarantee readable text, color accuracy or fidelity to the original resolution.
- When the first choice misses the target, the application tries the next higher quality if available, then the training-selected AVIF fallback (60, 70 or 80) unless already attempted, then lossless PNG. A larger output is possible.
- The file-size comparison includes any resizing. The measured processing time covers feature extraction, prediction, encoding, decoding and verification. It excludes file transfer, reference preparation and preview rendering.

## Research

[Study protocol and results](study/README.md) documents 500 images, 18,500 compression measurements, five-fold family-aware tuning and held-out testing. The validation-selected model reduced aggregate bytes by 29.77% against verified fixed AVIF Q70 at a minimum SSIM of 0.95 on 75 test images. Both met the threshold after verification. Mean SSIM differed (0.9672 vs 0.9860).

## Verification and training

With the environment active, run these commands from the repository root.

```bash
python -m unittest discover -s tests
python src/verify.py
python src/train.py
python src/verify.py model/retrained.npz
```

The first two commands test the shipped model. The last two are optional. Retraining writes a separate artifact. CPU library differences may affect exact choices. The verification command reports differences from 225 recorded test decisions across three thresholds. Keep the shipped weights for the original comparison. The demo reads numeric arrays with pickle disabled.

The UI and sample artwork live in web/. Server, preprocessing and inference code live in src/. Only the original selector is included under model/. No private inputs or raw training images are needed.
