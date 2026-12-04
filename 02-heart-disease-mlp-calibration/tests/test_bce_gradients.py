"""Hand-derived gradients for BCEWithLogitsLoss vs PyTorch autograd."""
import torch
import torch.nn.functional as F


def test_bce_with_logits_linear_gradient():
    torch.manual_seed(0)
    X = torch.randn(40, 13, dtype=torch.float64)
    y = torch.randint(0, 2, (40, 1), dtype=torch.float64)
    W = torch.randn(13, 1, dtype=torch.float64, requires_grad=True)
    b = torch.randn(1, dtype=torch.float64, requires_grad=True)

    logits = X @ W + b
    loss = F.binary_cross_entropy_with_logits(logits, y)
    loss.backward()

    with torch.no_grad():
        p = torch.sigmoid(logits)
        d_logits = (p - y) / X.shape[0]
        assert torch.allclose(W.grad, X.T @ d_logits)
        assert torch.allclose(b.grad, d_logits.sum(0))


def test_bce_one_hidden_relu_gradient():
    torch.manual_seed(1)
    X = torch.randn(32, 6, dtype=torch.float64)
    y = torch.randint(0, 2, (32, 1), dtype=torch.float64)
    W1 = torch.randn(6, 8, dtype=torch.float64, requires_grad=True)
    b1 = torch.randn(8, dtype=torch.float64, requires_grad=True)
    W2 = torch.randn(8, 1, dtype=torch.float64, requires_grad=True)
    b2 = torch.randn(1, dtype=torch.float64, requires_grad=True)

    z1 = X @ W1 + b1
    h1 = torch.relu(z1)
    logits = h1 @ W2 + b2
    F.binary_cross_entropy_with_logits(logits, y).backward()

    with torch.no_grad():
        d_logits = (torch.sigmoid(logits) - y) / X.shape[0]
        d_W2 = h1.T @ d_logits
        d_b2 = d_logits.sum(0)
        d_z1 = (d_logits @ W2.T) * (z1 > 0)
        d_W1 = X.T @ d_z1
        d_b1 = d_z1.sum(0)
        assert torch.allclose(W2.grad, d_W2)
        assert torch.allclose(b2.grad, d_b2)
        assert torch.allclose(W1.grad, d_W1)
        assert torch.allclose(b1.grad, d_b1)


if __name__ == "__main__":
    test_bce_with_logits_linear_gradient()
    test_bce_one_hidden_relu_gradient()
    print("All BCE gradient checks passed.")
