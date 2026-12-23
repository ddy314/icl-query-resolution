"""Check the change of basis and cancellation in Theorem 2 on a saved model.

This is a numerical check of pointwise identities. It cannot establish a
length-uniform bound from a finite checkpoint.
"""
from pathlib import Path
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "attention" / "code"))
from model import Model


def main():
    torch.set_num_threads(1)
    torch.manual_seed(49182)
    torch.set_default_dtype(torch.float64)
    model = Model().eval()
    state = ROOT / "reversal" / "weights" / "s419_m64_u9600.pt"
    model.load_state_dict(torch.load(state, map_location="cpu", weights_only=True))
    model.requires_grad_(False)
    k, m = 16, 64
    q = torch.cos(torch.pi * (torch.arange(m)[:, None] + .5) * torch.arange(m) / m)
    q *= (2 / m) ** .5
    q[:, 0] /= 2 ** .5
    torch.testing.assert_close(q.T @ q, torch.eye(m), atol=1e-12, rtol=0)
    c = torch.randn(1, 64, 6)
    xi = torch.randn(m, 3)
    direction = torch.randn(3, 3)

    def output(x):
        return (model(c, x[None] * 2 ** .5)[0] * direction).sum()

    # Compute the Hessian twice with independent autograd graphs. The second
    # graph has only the newly added Gaussian coordinates as variables.
    def output_high(h):
        return output(q @ torch.cat((xi[:k], h)))

    with sdpa_kernel(SDPBackend.MATH):
        full = torch.autograd.functional.hessian(output, q @ xi)
        high = torch.autograd.functional.hessian(output_high, xi[k:])
    errors = []
    basis = q[:, k:]
    for a, b in ((0, 1), (1, 2), (0, 2)):
        mixed = full[:, a, :, b] - full[:, b, :, a]
        observed = high[:, a, :, b] - high[:, b, :, a]
        errors += [mixed.diagonal().abs().max().item(),
                   (basis.T @ mixed @ basis - observed).abs().max().item()]
        assert observed.abs().max() > 1e-7  # Eliminate a vacuous zero test.
    for a in range(3):
        trace = ((basis @ basis.T) * full[:, a, :, a]).sum()
        errors.append(abs(trace - high[:, a, :, a].trace()).item())
    assert max(errors) < 1e-10, errors
    print(f"Slot and high-band Hessian identities: maximum error {max(errors):.3g}")


if __name__ == "__main__":
    main()
