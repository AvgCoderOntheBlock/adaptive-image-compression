"""Numeric arrays only. The demo never deserializes Python objects."""

from pathlib import Path
import numpy as np
import torch
from net import network

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "model" / "selector.npz"


def export(b, path):
    assert b["kind"] == "mlp" and b.get("scope", "multi") == "multi"
    with open(path, "wb") as f:
        np.savez_compressed(
            f,
            **b["state"],
            **{f"s{i}": v for i, v in enumerate(b["stats"])},
            cols=np.array(b["cols"], dtype=str),
            codec=np.array(b["codec"], dtype=str),
            q=b["q"],
            codes=b["codes"],
        )


def load(path=WEIGHTS):
    with np.load(path, allow_pickle=False) as a:
        model = network()
        model.load_state_dict({k: torch.from_numpy(a[k]) for k in model.state_dict()})
        return dict(
            model=model.eval(),
            stats=[a[f"s{i}"] for i in range(4)],
            cols=a["cols"].tolist(),
            codec=a["codec"],
            q=a["q"],
            codes=a["codes"],
            kind="mlp",
        )
