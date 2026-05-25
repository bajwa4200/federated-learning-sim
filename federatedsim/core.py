import numpy as np

def make_clients(k: int = 3, per_client: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    clients = []
    for label in range(k):
        mean = rng.normal(size=2) * 2
        x = rng.normal(size=(per_client, 2)) + mean
        y = np.full(per_client, label)
        clients.append((x, y))
    return clients

def train_local(x, y, weights, bias, lr=0.3, steps=120):
    w, b = weights.copy(), bias.copy()
    k = int(y.max()) + 1
    y_oh = np.zeros((len(y), k))
    y_oh[np.arange(len(y)), y.astype(int)] = 1
    for _ in range(steps):
        scores = x @ w + b
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        prob = exp / exp.sum(axis=1, keepdims=True)
        grad_w = x.T @ (prob - y_oh) / len(y)
        grad_b = (prob - y_oh).mean(axis=0)
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b

def fedavg(rounds: int = 5, seed: int = 0):
    clients = make_clients(seed=seed)
    k = max(int(y.max()) for _, y in clients) + 1
    w = np.zeros((2, k))
    b = np.zeros(k)
    for _ in range(rounds):
        ws, bs = [], []
        for x, y in clients:
            lw, lb = train_local(x, y, w, b)
            ws.append(lw)
            bs.append(lb)
        w = np.mean(ws, axis=0)
        b = np.mean(bs, axis=0)
    # accuracy
    correct = 0
    total = 0
    for x, y in clients:
        pred = np.argmax(x @ w + b, axis=1)
        correct += (pred == y).sum()
        total += len(y)
    return {"weights": w, "bias": b, "accuracy": correct / total}
