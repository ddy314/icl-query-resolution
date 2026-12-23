"""Independent checks of the archived tables, orbit algebra, and held-out splits."""

import hashlib
import json
from math import factorial

import numpy as np
import pandas as pd
from analyze import MODELS, OUT, center, read
from four_pass import operators
from geometry import design


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    audit = {"scores": {}, "design": {}, "model_rows": {}}
    R, K, D = operators()
    # All 24 one-hot item/order outcomes test the operators, including the
    # variance upper bound that implies the four-pass sufficient condition.
    identity = np.eye(24)
    P = design(4)["P"]
    A = design(4)["PA"]
    H = identity - 1 / 24 - P - A
    assert np.linalg.eigvalsh(H - (K - 1 / 24)).min() > -1e-10
    assert np.linalg.eigvalsh(R - D).min() > -1e-10
    assert np.allclose(K @ D, D) and np.allclose(D @ K, D)
    for n in [4, 5]:
        d = design(n)
        # Use a separate least-squares construction to recover the subspace.
        X = d["X"]
        whole = identity if n == 4 else np.eye(factorial(n))
        residual = (whole - 1 / factorial(n) - d["P"]) @ X
        assert np.allclose(residual @ np.linalg.pinv(residual, rcond=1e-10), d["PA"])
        audit["design"][n] = {
            k: round(float(np.trace(d[k]))) for k in ("P", "PA", "N", "Nslot", "PS")
        }
    common = {}
    for key in MODELS:
        count = 0
        panels = ["dev4", "test4", "test5", "acl4", "sst", "gap"]
        if key != "pythia":
            panels.extend(["heldout", "acl8"])
        for panel in panels:
            file = OUT / f"{key}-{panel}.csv"
            table = pd.read_csv(file, dtype={"order": str, "labels": str})
            count += len(table)
            audit["scores"][file.name] = {"sha256": digest(file), "rows": len(table)}
            # Original row ids and permutations have to match, despite
            # different tokenizers. The label decoder is part of the design.
            meta = table.drop(
                columns=["tokens", "score", "logit_a_minus_b"], errors="ignore"
            )
            if panel in common:
                pd.testing.assert_frame_equal(common[panel], meta)
            else:
                common[panel] = meta
            if panel in ("gap", "heldout", "sst", "acl8"):
                continue
            one, full, short = read(key, panel)
            n = int(panel[-1])
            geo = design(n)
            a = center(full) @ geo["PA"]
            # Closed path formulation, written independently of edge signs.
            v = np.eye(n) - 1 / n
            w = short[0] @ geo["contrast"]
            W = np.zeros((n, n))
            for (i, j), val in zip(geo["edges"], w):
                W[i, j] = val
                W[j, i] = -val
            path = v[geo["p"]]
            accum = np.einsum("bti,ij,btj->b", path.cumsum(1) - path, W, path)
            assert np.allclose(accum, geo["A"] @ w, atol=1e-8)
            if n == 4:
                ix = {tuple(z): i for i, z in enumerate(geo["p"])}
                cyclic = np.arange(n)
                alt = (
                    sum(
                        full[:, ix[tuple(np.roll(cyclic, i))]]
                        - full[:, ix[tuple(np.roll(cyclic[::-1], i))]]
                        for i in range(n)
                    )
                    / 8
                )
                assert np.allclose(a[:, 0], alt, atol=1.0e-10)
        audit["model_rows"][key] = count
    assert not set(common["test4"].row) & set(common["test5"].row)
    assert not set(common["gap"].row) & set(common["acl4"].row)
    assert not set(common["acl8"].row) & (
        set(common["gap"].row) | set(common["acl4"].row)
    )
    assert not set(common["sst"].row) & set(common["heldout"].row)
    assert not list(OUT.glob("*.partial"))
    for file in OUT.glob("*.csv"):
        vals = pd.read_csv(file).select_dtypes(include=np.number)
        assert np.isfinite(vals.to_numpy()).all(), file
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(
        "Raw table rows by model, including reused bridge scores:", audit["model_rows"]
    )
    print("All score panels, splits and signed-area identities passed.")


if __name__ == "__main__":
    main()
