"""Hand-derived CrossEntropy + Softmax gradients verified against PyTorch autograd."""
import torch
import torch.nn.functional as F


def test_cross_entropy_softmax_gradient():
    torch.manual_seed(0)
    X = torch.randn(30, 8, dtype=torch.float64)
    y = torch.randint(0, 10, (30,))
    W = torch.randn(8, 10, dtype=torch.float64, requires_grad=True)
    b = torch.randn(10, dtype=torch.float64, requires_grad=True)

    logits = X @ W + b
    F.cross_entropy(logits, y).backward()

    with torch.no_grad():
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(y, num_classes=10).to(torch.float64)
        d_logits = (probs - one_hot) / X.shape[0]
        assert torch.allclose(W.grad, X.T @ d_logits)
        assert torch.allclose(b.grad, d_logits.sum(0))


if __name__ == "__main__":
    test_cross_entropy_softmax_gradient()
    print("All CrossEntropy gradient checks passed.")
