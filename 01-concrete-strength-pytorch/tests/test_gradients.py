"""Sanity checks: hand-derived gradients must match PyTorch autograd.

Run:  python -m pytest tests   (or simply  python tests/test_gradients.py)
"""
import torch


def test_mse_gradient_linear_model():
    torch.manual_seed(0)
    X, y = torch.randn(50, 8, dtype=torch.float64), torch.randn(50, 1, dtype=torch.float64)
    W = torch.randn(8, 1, dtype=torch.float64, requires_grad=True)
    b = torch.randn(1, dtype=torch.float64, requires_grad=True)
    torch.mean((X @ W + b - y) ** 2).backward()

    r = (X @ W + b - y).detach()
    n = X.shape[0]
    assert torch.allclose(W.grad, 2 / n * X.T @ r)
    assert torch.allclose(b.grad, 2 / n * r.sum(0))


def test_backprop_one_hidden_relu_layer():
    torch.manual_seed(1)
    X, y = torch.randn(40, 3, dtype=torch.float64), torch.randn(40, 1, dtype=torch.float64)
    p = {k: torch.randn(*s, dtype=torch.float64, requires_grad=True)
         for k, s in {"W1": (3, 5), "b1": (5,), "W2": (5, 1), "b2": (1,)}.items()}
    z = X @ p["W1"] + p["b1"]
    out = torch.relu(z) @ p["W2"] + p["b2"]
    torch.mean((out - y) ** 2).backward()

    with torch.no_grad():
        h = torch.relu(z)
        d_out = 2 / X.shape[0] * (out - y)
        d_z = (d_out @ p["W2"].T) * (z > 0)
        manual = {"W2": h.T @ d_out, "b2": d_out.sum(0), "W1": X.T @ d_z, "b1": d_z.sum(0)}
    for k in p:
        assert torch.allclose(p[k].grad, manual[k]), k


if __name__ == "__main__":
    test_mse_gradient_linear_model()
    test_backprop_one_hidden_relu_layer()
    print("all gradient checks passed")
