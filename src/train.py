"""Fit the chosen network using only the training split."""

import pandas as pd
import numpy as np
from net import fit
from weights import ROOT, export


def data(split):
    folder = ROOT / "study/data"
    f = pd.read_csv(
        folder / f"features_{split}.csv", index_col=0, float_precision="round_trip"
    )
    d = pd.read_csv(folder / f"{split}.csv", float_precision="round_trip")
    grid = sorted(set(zip(d.codec, d.quality)))
    assert len(grid) == 37 and len(d) == len(f) * 37 and (d.split == split).all()
    d = d.set_index(["image_id", "codec", "quality"]).loc[
        [(i, c, q) for i in f.index for c, q in grid]
    ]
    codec, q = map(np.array, zip(*grid))
    codes = np.column_stack([codec == k for k in sorted(set(codec))] + [q]).astype(
        float
    )
    cols = list(f.columns[3:])
    x = np.concatenate(
        [
            np.repeat(f[cols].values[:, None, :], 37, axis=1),
            np.broadcast_to(codes, (len(f), 37, 4)),
        ],
        axis=2,
    )
    y = np.column_stack([d.ssim, np.log(d.bpp)]).reshape(-1, 37, 2)
    return x, y, dict(cols=cols, codec=codec, q=q, codes=codes, kind="mlp"), d


if __name__ == "__main__":
    x, y, b, _ = data("train")
    assert len(x) == 350
    model, stats, _, _ = fit(x, y, np.arange(len(x)), None, 42, epochs=70)
    export(
        dict(
            **b,
            state={k: v.numpy() for k, v in model.state_dict().items()},
            stats=stats,
        ),
        ROOT / "model/retrained.npz",
    )
    print("Saved model/retrained.npz")
