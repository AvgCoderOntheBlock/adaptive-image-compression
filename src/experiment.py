import json, hashlib, platform
from importlib.metadata import version
import numpy as np, pandas as pd, joblib, torch
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from scipy.stats import wilcoxon
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from net import fit, predict
from policy import attempts

from train import data
from weights import ROOT

root = ROOT / "outputs"


def sha(b):
    return hashlib.sha256(b).hexdigest()


env = dict(
    python=platform.python_version(),
    packages={
        k: version(k)
        for k in [
            "scikit-learn",
            "torch",
            "pandas",
            "numpy",
            "scipy",
            "Pillow",
            "scikit-image",
            "matplotlib",
            "joblib",
        ]
    },
    code={p.name: sha(p.read_bytes()) for p in sorted((ROOT / "src").glob("*.py"))},
    inputs={
        p.name: sha(p.read_bytes()) for p in sorted((ROOT / "study/data").glob("*.csv"))
    },
)
key = sha(json.dumps(env, sort_keys=True).encode())[:16]
cache = root / key
out = cache / "report"
models = cache / "models"
for p in (out, models):
    p.mkdir(exist_ok=True, parents=True)


def write(n, v):
    p = out / n
    p.write_text(json.dumps(v, indent=2, allow_nan=False))


def csv(n, rows):
    pd.DataFrame(rows).to_csv(out / (n + ".csv"), index=False)


def memo(n, fn):
    p = cache / (n + ".joblib")
    if p.exists():
        return joblib.load(p)
    v = fn()
    tmp = p.with_suffix(".tmp")
    joblib.dump(v, tmp, compress=1)
    tmp.replace(p)
    return v


write("environment.json", env)
m = pd.read_csv(ROOT / "study/data/split.csv")
assert m.split.value_counts().to_dict() == dict(train=350, validation=75, test=75)
assert m.image_id.is_unique and m.groupby("family").split.nunique().max() == 1
m = m.set_index("image_id")
print("Run", key, "FULL", m.split.value_counts().to_dict())
grid = [
    (c, v)
    for c in ["AVIF", "JPEG", "WEBP"]
    for v in [5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 95]
    if c != "AVIF" or v not in (25, 90)
]
codec = np.array([c for c, v in grid])
q = np.array([v for c, v in grid])
codes = np.column_stack([codec == k for k in sorted(set(codec))] + [q]).astype(float)
taus = [0.90, 0.95, 0.98]


def dataset(part):
    x, y, b, d = data(part)
    ids = d.index.get_level_values(0).unique()
    assert set(ids) == set(m.index[m.split == part])
    assert np.array_equal(b["codes"], codes)
    assert (d.family.values == np.repeat(m.loc[ids, "family"].values, 37)).all()
    a = {
        k: d[k].values.reshape(-1, 37)
        for k in [
            "size_bytes",
            "ssim",
            "bpp",
            "lpips",
            "psnr_db",
            "encode_ms",
            "decode_ms",
        ]
    }
    m.loc[ids, "png_bytes"] = d.png_bytes.values[::37]
    m.loc[ids, "width"] = d.width.values[::37]
    m.loc[ids, "height"] = d.height.values[::37]
    return dict(ids=ids, X=x, Y=y, cols=b["cols"], **a)


tr = dataset("train")
X, Y = tr["X"], tr["Y"]
groups = m.loc[tr["ids"], "family"].values
folds = list(GroupKFold(5, shuffle=True, random_state=707).split(X, groups=groups))
kinds = ["forest", "hist", "mlp"]


def build(k, h, idx, xx=X):
    if k == "mlp":
        model, stats, _, _ = fit(xx, Y, idx, None, 42, epochs=h)
        return dict(
            kind=k,
            state={n: v.numpy() for n, v in model.state_dict().items()},
            stats=stats,
        )

    def tree():
        if k == "forest":
            return RandomForestRegressor(
                n_estimators=80,
                min_samples_leaf=h,
                max_features=0.8,
                n_jobs=1,
                random_state=42,
            )
        return HistGradientBoostingRegressor(
            max_iter=150, max_leaf_nodes=h, early_stopping=False, random_state=42
        )

    return dict(
        kind=k,
        models=[
            tree().fit(xx[idx].reshape(-1, 24), Y[idx, :, j].ravel()) for j in range(2)
        ],
    )


def infer(b, x):
    a = x.reshape(-1, 24)
    if b["kind"] == "mlp":
        p = predict(b["model"], b["stats"], a)
    else:
        p = np.column_stack([t.predict(a) for t in b["models"]])
    assert np.isfinite(p).all()
    return p.reshape(-1, 37, 2)


def restore(b):
    if b["kind"] == "mlp":
        from net import network

        b["model"] = network()
        b["model"].load_state_dict(
            {k: torch.from_numpy(v) for k, v in b["state"].items()}
        )
        b["model"].eval()
    return b


def metrics(p, y):
    err = p - y
    return {
        n + "_" + s: float(fn(err[:, :, j]))
        for j, n in enumerate(["ssim", "logbpp"])
        for s, fn in [
            ("mae", lambda v: np.abs(v).mean()),
            ("rmse", lambda v: np.sqrt((v * v).mean())),
        ]
    }


def cvfit(k, h, a, b):
    p = infer(restore(build(k, h, a)), X[b])
    return dict(
        **metrics(p, Y[b]), score=float(np.mean(abs(p - Y[b]) / Y[a].std((0, 1))))
    )


cv = []
best = {}
for k, hs in zip(kinds, [[1, 4], [15, 31], [30, 70]]):
    for h in hs:
        for j, (a, b) in enumerate(folds):
            print("Grouped CV", k, h, j + 1, "/5")
            cv.append(
                dict(
                    model=k,
                    parameter=h,
                    fold=j + 1,
                    **memo(f"cv-{k}-{h}-{j}", lambda: cvfit(k, h, a, b)),
                )
            )
        csv("grouped_cv", cv)
    best[k] = int(
        pd.DataFrame(cv).query("model==@k").groupby("parameter").score.mean().idxmin()
    )
print("Chosen parameters", best)
allidx = np.arange(len(X))
bundles = {k: memo("final-" + k, lambda: build(k, best[k], allidx)) for k in kinds}


def pool(s):
    return np.arange(37) if s == "multi" else np.flatnonzero(codec == s)


def fixed(t):
    cost = np.where(
        tr["ssim"] >= t, tr["size_bytes"], m.loc[tr["ids"], "png_bytes"].values[:, None]
    ).sum(0)
    return {
        s: int(pool(s)[cost[pool(s)].argmin()])
        for s in ["multi", "JPEG", "AVIF", "WEBP"]
    }


base = {t: fixed(t) for t in taus}
write("fixed.json", {t: {s: grid[j] for s, j in f.items()} for t, f in base.items()})
for k, b in bundles.items():
    b.update(cols=tr["cols"], codec=codec, q=q, codes=codes, fixed=base[0.95])
    joblib.dump(b, models / (k + ".joblib"), compress=1)
    restore(b)


def replay(d, preds):
    rows = []
    for t in taus:
        for n, i in enumerate(d["ids"]):
            r = m.loc[i]

            def record(name, order, oracle=False):
                used = []
                for j in order:
                    used.append(int(j))
                    if d["ssim"][n, j] >= t:
                        break
                else:
                    j = None
                png = j is None
                size = int(r.png_bytes if png else d["size_bytes"][n, j])
                rows.append(
                    dict(
                        image_id=i,
                        category=r.category,
                        family=r.family,
                        threshold=t,
                        policy=name,
                        codec="PNG" if png else codec[j],
                        quality=None if png else q[j],
                        size=size,
                        bpp=8 * size / (r.width * r.height),
                        ssim=1 if png else d["ssim"][n, j],
                        lpips=0 if png else d["lpips"][n, j],
                        psnr_db=np.inf if png else d["psnr_db"][n, j],
                        png=int(png),
                        first_pass=None if oracle else int(len(used) == 1 and not png),
                        attempts=len(used) + int(png)
                        if not oracle
                        else len(pool(name.split("-")[1])) + int(png),
                        first_codec=None if oracle else codec[used[0]],
                        first_q=None if oracle else q[used[0]],
                        first_ssim=None if oracle else d["ssim"][n, used[0]],
                    )
                )

            for s in ["JPEG", "WEBP", "AVIF", "multi"]:
                record("fixed-" + s, [base[t][s]])
            for s in ["AVIF", "multi"]:
                ok = [j for j in pool(s) if d["ssim"][n, j] >= t]
                record(
                    "oracle-" + s,
                    [min(ok, key=lambda j: d["size_bytes"][n, j])] if ok else [],
                    True,
                )
                for k, p in preds.items():
                    record(
                        k + "-" + s,
                        attempts(dict(codec=codec, q=q, fixed=base[t]), p[n], t, s),
                    )
    frame = pd.DataFrame(rows)
    assert (frame.ssim >= frame.threshold).all() and len(frame) == len(d["ids"]) * 36
    return frame


def evaluate(part, d):
    preds = {k: infer(b, d["X"]) for k, b in bundles.items()}
    csv(
        part + "_regression",
        [dict(model=k, **metrics(p, d["Y"])) for k, p in preds.items()],
    )
    df = replay(d, preds)
    csv(part + "_decisions", df)

    def summary(keys):
        return df.groupby(keys, as_index=False).agg(
            images=("size", "size"),
            total_bytes=("size", "sum"),
            mean_bpp=("bpp", "mean"),
            first_pass=("first_pass", "mean"),
            png_rate=("png", "mean"),
            mean_attempts=("attempts", "mean"),
            ssim=("ssim", "mean"),
            lpips=("lpips", "mean"),
        )

    s = summary(["threshold", "policy"])
    s["gap_percent"] = 100 * (
        s.total_bytes
        / s.threshold.map(
            s[s.policy == "oracle-multi"].set_index("threshold").total_bytes
        )
        - 1
    )
    csv(part + "_summary", s)
    csv(part + "_categories", summary(["threshold", "category", "policy"]))
    return df, s


va = dataset("validation")
vd, vs = evaluate("validation", va)
choice = (
    vs[(vs.threshold == 0.95) & vs.policy.str.startswith(tuple(kinds))]
    .sort_values(["total_bytes", "mean_attempts", "policy"])
    .iloc[0]
    .policy
)
kind, scope = choice.split("-")
print("Validation selected", choice)
bundle = joblib.load(models / (kind + ".joblib"))
bundle["scope"] = scope
joblib.dump(bundle, models / "selected.joblib", compress=1)
write(
    "selection.json",
    dict(
        policy=choice,
        parameters=best,
        model_sha=sha((models / "selected.joblib").read_bytes()),
        criterion="Minimum validation bytes after verification at 0.95, then attempts, then name",
    ),
)
# Development diagnostics never use the test partition.
diag = []
for pct in [25, 50, 75, 100]:
    order = np.random.default_rng(707).permutation(np.unique(groups))
    idx = np.flatnonzero(np.isin(groups, order[: int(np.ceil(len(order) * pct / 100))]))
    for k in kinds:
        print("Learning curve", pct, k)
        p = memo(
            f"curve-{pct}-{k}",
            lambda: infer(
                bundles[k] if pct == 100 else restore(build(k, best[k], idx)), va["X"]
            ),
        )
        diag.append(dict(model=k, percent=pct, images=len(idx), **metrics(p, va["Y"])))
csv("learning", diag)
abl = []
for name, sl in [
    ("full", []),
    ("no_color", list(range(1, 10))),
    ("no_texture", list(range(10, 20))),
    ("no_content", list(range(20))),
]:
    xx = X.copy()
    vv = va["X"].copy()
    xx[:, :, sl] = 0
    vv[:, :, sl] = 0
    p = memo(
        "ablation-" + name,
        lambda: infer(
            bundles["hist"] if not sl else build("hist", best["hist"], allidx, xx), vv
        ),
    )
    abl.append(dict(setting=name, **metrics(p, va["Y"])))
csv("hist_ablation", abl)
imp = []
for j, col in enumerate(tr["cols"]):
    v = va["X"].copy()
    v[:, :, j] = v[np.random.default_rng(707).permutation(len(v)), :, j]
    imp.append(dict(feature=col, **metrics(infer(bundles[kind], v), va["Y"])))
csv("validation_permuted_errors", imp)
print("Selection frozen. Evaluating held-out test data.")
te = dataset("test")
td, ts = evaluate("test", te)
primary = td[td.threshold == 0.95]
wide = primary.pivot(index="image_id", columns="policy", values="size")
fam = wide.groupby(m.loc[wide.index, "family"]).sum()
ix = np.random.default_rng(707).integers(len(fam), size=(5000, len(fam)))


def compare(a, b):
    x, y = fam[a].values, fam[b].values
    savings = lambda x, y: 100 * (1 - x / y)
    lo, hi = np.percentile(savings(x[ix].sum(1), y[ix].sum(1)), [2.5, 97.5])
    return dict(
        method=a,
        baseline=b,
        savings_pct=savings(x.sum(), y.sum()),
        ci_low=lo,
        ci_high=hi,
        p_value=wilcoxon(x - y).pvalue if (x != y).any() else 1.0,
    )


pairs = [
    compare(choice, b)
    for b in ["fixed-multi", "fixed-AVIF", "fixed-JPEG", "fixed-WEBP", "oracle-multi"]
] + [compare(k + "-multi", k + "-AVIF") for k in kinds + ["oracle"]]
stats = pd.DataFrame(pairs).sort_values("p_value")
stats["holm_p"] = np.minimum(
    1, np.maximum.accumulate(stats.p_value.values * np.arange(len(stats), 0, -1))
)
csv("paired_comparisons", stats)


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(out / (name + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


plt.rcParams.update(
    {"axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
)
s = ts[ts.threshold == 0.95].sort_values("total_bytes", ascending=False)
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(
    s.policy,
    s.total_bytes / 1e6,
    color=[
        "#008574" if x == choice else "#b0bbc7" if x.startswith("oracle") else "#3866ab"
        for x in s.policy
    ],
)
ax.set(
    xlabel="Total output size (MB, decimal)",
    title="Verified storage on held-out images at SSIM ≥ 0.95",
)
savefig(fig, "storage")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, y, label in zip(
    axes,
    ["ssim_mae", "logbpp_mae"],
    ["SSIM mean absolute error", "Log BPP mean absolute error"],
):
    for k, d in pd.DataFrame(diag).groupby("model"):
        ax.plot(d.images, d[y], "o-", label=k)
    ax.set(xlabel="Training images", ylabel=label)
axes[1].legend()
savefig(fig, "learning")
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for name in ["fixed-multi", choice, "oracle-multi"]:
    d = ts[ts.policy == name]
    axes[0].plot(d.threshold, d.total_bytes / 1e6, "o-", label=name)
    if name != "oracle-multi":
        axes[1].plot(d.threshold, 100 * (1 - d.first_pass), "o-", label=name)
for ax, y in zip(axes, ["Total size (MB)", "First-attempt violation (%)"]):
    ax.set(xlabel="SSIM threshold", ylabel=y, xticks=taus)
    ax.legend()
savefig(fig, "thresholds")
print("Analysis complete", out)
