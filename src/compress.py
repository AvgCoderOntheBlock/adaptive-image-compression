"""Standalone compressor. Load only joblib models you trained or trust."""

import io, time, json
import numpy as np
from PIL import Image, ImageOps, ImageCms
from skimage.metrics import structural_similarity
from net import predict
from features import extract
from policy import attempts


options = {
    "AVIF": dict(speed=6, subsampling="4:2:0", max_threads=1, codec="aom"),
    "WEBP": dict(lossless=False, method=4),
    "JPEG": dict(optimize=True, subsampling="4:2:0"),
}


def prepare(raw):
    im = ImageOps.exif_transpose(raw)
    if "A" in im.getbands() or "transparency" in im.info:
        rgba = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), rgba).convert(
            "RGB"
        )
    if im.info.get("icc_profile") and im.mode in ("RGB", "CMYK"):
        im = ImageCms.profileToProfile(
            im,
            ImageCms.ImageCmsProfile(io.BytesIO(im.info["icc_profile"])),
            ImageCms.createProfile("sRGB"),
            outputMode="RGB",
        )
    im = im.convert("RGB")
    im.thumbnail((1024, 1024), Image.Resampling.LANCZOS, reducing_gap=None)
    im.info.clear()
    if min(im.size) < 11:
        raise ValueError("Reference too small for 11-pixel SSIM window")
    return im


def decide(im, b, scope, tau):
    start = time.perf_counter()
    features = extract(im)
    mid = time.perf_counter()
    data = np.column_stack(
        [np.tile([features[c] for c in b["cols"]], (37, 1)), b["codes"]]
    )
    if b["kind"] == "mlp":
        pred = predict(b["model"], b["stats"], data)
    else:
        pred = np.column_stack([tree.predict(data) for tree in b["models"]])
    order = attempts(b, pred, tau, scope)
    return order, (mid - start) * 1e3, (time.perf_counter() - mid) * 1e3


def compress(im, b, scope="multi", tau=0.95):
    start = time.perf_counter()
    setting = {0.90: 60, 0.95: 70, 0.98: 80}[tau]
    idx = int(np.flatnonzero((b["codec"] == "AVIF") & (b["q"] == setting))[0])
    b = dict(b, fixed={"multi": idx, "AVIF": idx})
    if scope == "fixed":
        order = [b["fixed"]["multi"]]
        ft = pred = 0
    else:
        order, ft, pred = decide(im, b, scope, tau)
    y = np.asarray(im.convert("L"))
    log = []
    enc = dec = verify = 0
    for j in [*order, None]:
        fmt, q = (
            (str(b["codec"][j]), int(b["q"][j])) if j is not None else ("PNG", None)
        )
        opts = (
            dict(quality=q, **options[fmt]) if j is not None else {"compress_level": 6}
        )
        a = time.perf_counter()
        buf = io.BytesIO()
        im.save(buf, fmt, **opts)
        data = buf.getvalue()
        mid = time.perf_counter()
        with Image.open(io.BytesIO(data)) as raw:
            result = raw.convert("RGB")
        end = time.perf_counter()
        score = float(
            structural_similarity(
                y,
                np.asarray(result.convert("L")),
                data_range=255,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
            )
        )
        enc += 1000 * (mid - a)
        dec += 1000 * (end - mid)
        verify += 1000 * (time.perf_counter() - end)
        log.append(dict(codec=fmt, q=q, ssim=score, size=len(data)))
        if score >= tau:
            return data, dict(
                codec=fmt,
                quality=q,
                ssim=score,
                threshold=tau,
                size=len(data),
                first_pass=int(len(log) == 1),
                retries=len(log) - 1,
                png=int(fmt == "PNG"),
                feature_ms=ft,
                selection_ms=pred,
                encode_ms=enc,
                decode_ms=dec,
                ssim_ms=verify,
                total_ms=(time.perf_counter() - start) * 1e3,
                attempts=json.dumps(log),
            )
    raise RuntimeError("Lossless verification failed")
