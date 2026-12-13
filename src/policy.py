import numpy as np


def attempts(bundle, pred, tau, scope):
    codec, q = bundle["codec"], bundle["q"]
    fixed = bundle["fixed"][scope]
    if pred is None:
        return [fixed]
    pool = np.arange(len(q)) if scope == "multi" else np.flatnonzero(codec == "AVIF")
    ok = pool[pred[pool, 0] >= tau]
    first = ok[pred[ok, 1].argmin()] if len(ok) else pool[pred[pool, 0].argmax()]
    up = np.flatnonzero((codec == codec[first]) & (q > q[first]))
    return list(dict.fromkeys([int(first), *map(int, up[:1]), int(fixed)]))
