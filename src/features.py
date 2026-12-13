"""Content and geometry descriptors for a decoded RGB reference. No encoder inputs."""

import numpy as np
from scipy.fft import dctn
from PIL import Image


def extract(image):
    w, h = image.size
    if image.mode != "RGB" or min(w, h) < 8:
        raise ValueError("Expected RGB, at least 8 pixels per dimension")
    small = image.copy()
    small.thumbnail((256, 256), Image.Resampling.LANCZOS)
    a = np.asarray(small).astype(np.float32)
    hi = a.max(2)
    sat = (hi - a.min(2)) / np.maximum(hi, 1)
    q = a.astype(np.uint16) // 16
    palette = np.unique(q[:, :, 0] * 256 + q[:, :, 1] * 16 + q[:, :, 2]).size
    y = np.asarray(small.convert("L"))
    p = np.bincount(y.ravel(), minlength=256) / y.size
    p = p[p > 0]
    # Sample complete native-resolution blocks without rescaling away fine edges.
    ny, nx = h // 8, w // 8
    blocks = (
        np.asarray(image.convert("L"))[: ny * 8, : nx * 8]
        .reshape(ny, 8, nx, 8)
        .transpose(0, 2, 1, 3)
    )

    def indices(n):
        return ((np.arange(min(n, 32)) + 0.5) * n / min(n, 32)).astype(int)

    b = blocks[np.ix_(indices(ny), indices(nx))].reshape(-1, 8, 8).astype(np.float32)
    center = b[:, 1:-1, 1:-1]
    grad = (
        np.hypot(b[:, 1:-1, 2:] - b[:, 1:-1, :-2], b[:, 2:, 1:-1] - b[:, :-2, 1:-1]) / 2
    )
    lap = (
        b[:, 1:-1, 2:] + b[:, 1:-1, :-2] + b[:, 2:, 1:-1] + b[:, :-2, 1:-1] - 4 * center
    )
    edges = grad >= 20
    sd = b.std((1, 2))
    power = (dctn(b, axes=(1, 2), norm="ortho") ** 2).mean(0, dtype=np.float64)
    power[0, 0] = 0
    freq = np.indices((8, 8)).sum(0)
    total = power.sum()
    return dict(
        width=w,
        height=h,
        aspect=w / h,
        entropy_bits=-float(p @ np.log2(p)),
        luma_mean=float(y.mean()),
        luma_sd=float(y.std()),
        white_fraction=float((y >= 245).mean()),
        red_sd=float(a[:, :, 0].std()),
        green_sd=float(a[:, :, 1].std()),
        blue_sd=float(a[:, :, 2].std()),
        saturation_mean=float(sat.mean()),
        saturation_sd=float(sat.std()),
        palette_size=int(palette),
        edge_density=float(edges.mean()),
        edge_block_fraction=float(edges.any((1, 2)).mean()),
        gradient_mean=float(grad.mean()),
        laplacian_variance=float(lap.var()),
        block_sd_mean=float(sd.mean()),
        block_sd_p90=float(np.percentile(sd, 90)),
        flat_fraction=float((sd < 3).mean()),
        ac_power=float(total / 64),
        low_ac_share=float(power[freq <= 3].sum() / total) if total else 0.0,
        high_ac_share=float(power[freq >= 8].sum() / total) if total else 0.0,
    )
