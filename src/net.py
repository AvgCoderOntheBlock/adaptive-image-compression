import torch
from torch import nn

torch.set_num_threads(1)


def network():
    return nn.Sequential(
        nn.Linear(24, 64),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 2),
    )


def fit(X, Y, train, valid, seed, epochs=200):
    torch.manual_seed(seed)
    x = X[train].reshape(-1, 24)
    y = Y[train].reshape(-1, 2)
    stats = [v for a in [x, y] for v in [a.mean(0), a.std(0).clip(1e-7)]]
    a, b, c, d = stats

    def tensors(idx):
        return (
            torch.tensor((X[idx].reshape(-1, 24) - a) / b, dtype=torch.float32),
            torch.tensor((Y[idx].reshape(-1, 2) - c) / d, dtype=torch.float32),
        )

    tx, ty = tensors(train)
    if valid is not None:
        vx, vy = tensors(valid)
    model = network()
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    best = float("inf")
    curve = []
    for ep in range(1, epochs + 1):
        model.train()
        for ix in torch.randperm(len(tx)).split(64):
            loss = (model(tx[ix]) - ty[ix]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        if valid is None:
            continue
        with torch.no_grad():
            v = (model(vx) - vy).square().mean().item()
            curve.append((ep, (model(tx) - ty).square().mean().item(), v))
        if v < best - 1e-6:
            best = v
            at = ep
            state = {k: p.clone() for k, p in model.state_dict().items()}
        if ep - at >= 20:
            break
    if valid is not None:
        model.load_state_dict(state)
    return model, stats, curve, at if valid is not None else epochs


@torch.inference_mode()
def predict(model, stats, x):
    a, b, c, d = stats
    return model(torch.tensor((x - a) / b, dtype=torch.float32)).numpy() * d + c
