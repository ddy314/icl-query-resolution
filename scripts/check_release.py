"""Cross-check the two new intervention streams and the main paired findings."""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import SEEDS, read, main as tables

ROOT = Path(__file__).resolve().parents[1]


def main():
    tables()
    for name in ("matched", "direction"):
        d = read(name)
        keys = ["seed", "rep"]
        if name == "matched":
            keys.insert(0, "r")
        assert len(d) == 1536 and np.isfinite(d.to_numpy()).all()
        assert set(d.seed) == set(SEEDS)
        assert not d.duplicated(keys).any()
        assert set(d.rep) == set(range(128 if name == "matched" else 256))
    fit = read("direction_fit").set_index("seed")
    assert set(fit.index) == set(SEEDS) and fit.index.is_unique
    for seed, group in d.groupby("seed"):
        cal = read(f"long{seed}").query("step == 9600")
        eta = fit.loc[seed, "eta"]
        assert np.isclose(eta, cal.J.sum() / cal.v.sum())
        assert np.allclose(group.component, eta**2 * group.v, atol=1e-7)
        expected = group.gap - eta * group.slope + eta**2 * group.v
        assert np.allclose(expected, group.no_area, atol=1e-6)
        err = group.total + group.component - 2*group.overlap
        assert np.allclose(err, group.unexplained, atol=1e-7)
        assert np.allclose(group.gap, group.fine-group.short, atol=1e-6)
    assert np.allclose(d.no_both - d.no_rest - d.no_area + d.gap,
                       2*(d.overlap-d.component), atol=1e-6)
    initial = read("holdout").groupby("seed").mean()
    assert (initial.long > initial.short).all()
    assert (initial.adjusted < initial.short).all()
    print("Nested comparisons, edit norms, calibration and paired risk identities passed.")


if __name__ == "__main__":
    main()
