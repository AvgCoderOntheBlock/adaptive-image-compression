"""Compare the exported selector against every held-out compression decision."""

from train import data
from weights import ROOT, load
from net import predict
from policy import attempts
import numpy as np, pandas as pd, sys

b = load(*sys.argv[1:])
x, y, meta, d = data("test")
p = predict(b["model"], b["stats"], x.reshape(-1, 24)).reshape(-1, 37, 2)
results = pd.read_csv(ROOT / "study/results/test_decisions.csv")
expected = results[results.policy == "mlp-multi"].set_index(["image_id", "threshold"])
bad = []
for n, i in enumerate(d.index.get_level_values(0).unique()):
    for t, q in [(0.9, 60), (0.95, 70), (0.98, 80)]:
        idx = int(np.flatnonzero((b["codec"] == "AVIF") & (b["q"] == q))[0])
        order = attempts(dict(b, fixed={"multi": idx}), p[n], t, "multi")
        r = expected.loc[(i, t)]
        used = 0
        for j in order:
            used += 1
            if y[n, j, 0] >= t:
                c = b["codec"][j]
                size = d.iloc[n * 37 + j].size_bytes
                break
        else:
            c = "PNG"
            size = d.iloc[n * 37].png_bytes
            used += 1
        if (c, size, used, b["codec"][order[0]], b["q"][order[0]]) != (
            r.codec,
            r["size"],
            r.attempts,
            r.first_codec,
            r.first_q,
        ):
            bad.append((i, t))
print(
    "Decisions matching first choice, output codec, bytes and attempts:",
    225 - len(bad),
    "/ 225",
)
if bad:
    raise SystemExit("Differences: " + str(bad[:5]))
