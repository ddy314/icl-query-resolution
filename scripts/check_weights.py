"""Load every distributed state dictionary without executing pickle globals."""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "attention" / "code"))
from model import Model


def main():
    torch.set_num_threads(1)
    net = Model().eval()
    assert sum(p.numel() for p in net.parameters()) == 136137
    for study, count in [("attention", 30), ("reversal", 36)]:
        files = sorted((ROOT / study / "weights").glob("*.pt"))
        assert len(files) == count
        for path in files:
            state = torch.load(path, weights_only=True, map_location="cpu")
            net.load_state_dict(state, strict=True)
            assert all(torch.isfinite(t).all() for t in state.values()), path
            with torch.no_grad():
                result = net(torch.zeros(1, 64, 6), torch.zeros(1, 64, 3))
            assert result.shape == (1, 3, 3) and torch.isfinite(result).all(), path
        print(f"{study}: loaded and tested {count} state dictionaries")


if __name__ == "__main__":
    main()
