"""Regenerate the research note tables and figures from the numerical outputs."""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
NOTE = ROOT / "note"
RES = ROOT / "results"
MODELS = {"pythia": "Pythia", "qwen": "Qwen", "smol": "SmolLM2"}
TABLES = {}
DRAFT = "--partial" in sys.argv
for file in [
    "summary",
    "ranking",
    "long",
    "completions",
    "extra",
    "gap",
    "cross",
    "heldout",
    "four-pass",
    "sst-transfer",
]:
    path = RES / (file + ".csv")
    if not path.exists() and DRAFT:
        continue
    TABLES[file] = (
        pd.read_csv(path).set_index(["model", "panel", "metric"]).sort_index()
    )


def get(m, p, k, t="summary"):
    try:
        row = TABLES[t].loc[(m, p, k)]
        return np.array([row.value, row.lo, row.hi])
    except KeyError:
        if DRAFT:
            return np.array([np.nan] * 3)
        raise


def number(m, p, k, t="summary", scale=100, n=1, ci=False):
    x = get(m, p, k, t) * scale
    if np.isnan(x[0]):
        return "--"
    v = [f"{i:.{n}f}" for i in x]
    if ci:
        return "$%s\\;[%s, %s]$" % tuple(v)
    return "$" + v[0] + "$"


def table(file, rows):
    (NOTE / (file + ".tex")).write_text(
        "".join(" & ".join(row) + r" \\" + "\n" for row in rows)
    )


def write_tables():
    ds = [("test4", "Wiki"), ("acl4", "ACL")]
    table(
        "completion_table",
        [
            [name, desc]
            + [
                number(m, "acl8", feat, "completions", ci=flag)
                for feat, flag in [
                    (code + "_share", False),
                    ("without_" + code, False),
                    ("remove_" + code, True),
                    ("only_" + code, False),
                    ("keep_" + code, True),
                ]
            ]
            for m, name in list(MODELS.items())[1:]
            for code, desc in [
                ("position", "Position"),
                ("area", "Area"),
                ("rest", "Rest"),
            ]
        ],
    )
    table(
        "decoding",
        [
            [label, name]
            + [
                number(m, panel, k, "ranking", ci=(k == "all_gain"))
                for k in ("linear", "allpairs", "all_gain", "path", "removed", "full")
            ]
            for panel, label in [
                ("test4", "Wiki 4"),
                ("acl4", "ACL 4"),
                ("test5", "Wiki 5"),
            ]
            for m, name in MODELS.items()
        ],
    )
    table(
        "nested8",
        [
            [name, rule]
            + [
                number(m, "acl8", code + "_" + k, "long", ci=(k == "delta_four"))
                for k in (
                    "short_four",
                    "long_four",
                    "delta_four",
                    "short_pair",
                    "long_pair",
                    "exact8",
                )
            ]
            for m, name in list(MODELS.items())[1:]
            for code, rule in [
                ("linear", "Net"),
                ("allpairs", "All"),
                ("path", "Path"),
                ("removed", r"Path $-a$"),
            ]
        ],
    )
    table(
        "nested_delta",
        [
            [name, desc]
            + [
                number(m, "acl8", code + "_adv_" + k, "long", ci=True)
                for k in ("short_four", "long_four", "delta_four")
            ]
            for m, name in list(MODELS.items())[1:]
            for code, desc in [("all", "All vs. Net"), ("path", "Path vs. edited")]
        ],
    )
    table(
        "main",
        [
            [label, name]
            + [
                number(m, p, k)
                for k in (
                    "position_share",
                    "area_share",
                    "explained",
                    "hit_full",
                    "hit_minus",
                )
            ]
            + [number(m, p, "drop", ci=True), number(m, p, "restored", "extra")]
            for p, label in ds
            for m, name in MODELS.items()
        ],
    )
    table(
        "controls",
        [
            [label, name]
            + [
                number(m, p, "hit_minus_pair"),
                number(m, p, "pair_drop", ci=True),
                number(m, p, "null_hit_adv_pair", "extra", ci=True),
                number(m, p, "pair_nll_cost", scale=1, n=2, ci=True),
            ]
            for p, label in ds
            for m, name in MODELS.items()
        ],
    )
    table(
        "nested",
        [
            [label, name]
            + [
                number(m, p, "binary_" + k, "extra")
                for k in ["short", "full", "minus", "restored"]
            ]
            + [number(m, p, "binary_diff_minus", "extra", ci=True)]
            for p, label in ds
            for m, name in MODELS.items()
        ],
    )
    table(
        "cross",
        [
            [MODELS[a], MODELS[b]]
            + [number(a + "->" + b, p, "explained", "cross", ci=True) for p, _ in ds]
            for a, b in [("pythia", "qwen"), ("smol", "qwen"), ("qwen", "smol")]
        ],
    )
    table(
        "five",
        [
            [name]
            + [
                number(m, "test5", k)
                for k in ["hit_full", "hit_minus", "area_share", "strict_res_share"]
            ]
            + [number(m, "test5", "strict_drop", ci=True)]
            for m, name in MODELS.items()
        ],
    )
    table(
        "gap",
        [
            [
                name,
                number(m, "contiguous", "amp", "gap", 1, 2),
                number(m, "spaced", "amp", "gap", 1, 2, True),
                number(m, "short", "full", "gap"),
                number(m, "spaced", "full", "gap"),
                number(m, "spaced", "drop", "gap", 100, 1, True),
            ]
            for m, name in MODELS.items()
        ],
    )
    exact = []
    for k in MODELS:
        path = RES / f"{k}-exact.csv"
        if path.exists():
            r = pd.read_csv(path).set_index("panel").loc["spaced"]
            exact.append("%d/%d ($p=%.3f$)" % (r.intact_only, r.edited_only, r.p_exact))
    (NOTE / "exact.tex").write_text(", ".join(exact))
    table(
        "sst",
        [
            [name]
            + [
                number(m, "sst", k)
                for k in [
                    "accuracy_two",
                    "accuracy",
                    "accuracy_no_area",
                    "position_share",
                    "area_share",
                ]
            ]
            + [
                number(m, "sst", "saving", scale=1000, n=2),
                number(m, "sst-heldout", "explained", "sst-transfer", ci=True),
            ]
            for m, name in MODELS.items()
        ],
    )
    table(
        "first",
        [
            [name]
            + [
                number(m, "sst", "brier_" + k, "four-pass", 1, 4)
                for k in ["single", "random4", "cyclic4", "paired4", "eight", "all"]
            ]
            for m, name in MODELS.items()
        ],
    )
    table(
        "second",
        [
            [name, s]
            + [
                number(m, "sst-heldout384", k + "_" + j, "heldout", scale, digits)
                for j in ["single", "random", "cyclic", "paired"]
            ]
            for m, name in list(MODELS.items())[1:]
            for s, k, scale, digits in [
                ("Accuracy", "acc", 100, 1),
                ("Brier", "brier", 1, 4),
            ]
        ],
    )
    table(
        "delta",
        [
            [name, s]
            + [
                number(m, "sst-heldout384", k + "_" + j, "heldout", scale, digits, True)
                for j in ["single", "random", "cyclic"]
            ]
            for m, name in list(MODELS.items())[1:]
            for s, k, scale, digits in [
                ("Accuracy", "gain", 100, 1),
                ("Brier", "save", 1000, 1),
            ]
        ],
    )


def figure():
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#becad1",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.titlesize": 10,
            "text.color": "#172e42",
            "axes.labelcolor": "#172e42",
            "xtick.color": "#365269",
            "ytick.color": "#172e42",
        }
    )
    f, axes = plt.subplots(
        1, 2, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [1, 1.1]}
    )
    for j, (ax, p, title) in enumerate(
        zip(
            axes,
            ["test4", "acl4"],
            ["WikiText-2   /   192 paragraphs", "ACL 2025   /   128 abstracts"],
        )
    ):
        y = np.arange(3)[::-1]
        vals = (
            np.array(
                [
                    [
                        get(m, p, "hit_full")[0],
                        get(m, p, "hit_minus")[0],
                        get(m, p, "restored", "extra")[0],
                    ]
                    for m in MODELS
                ]
            )
            * 100
        )
        ax.set_yticks(y, list(MODELS.values()))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e5ecee", lw=0.7)
        ax.tick_params(axis="both", length=0, pad=4)
        ax.set_title(title, pad=8)
        ax.set_ylim(-0.48, 2.48)
        ax.set_xlim(0, 100 if j else 50)
        ax.set_xticks(range(0, 101, 20) if j else range(0, 51, 10))
        ax.set_xlabel("First-place accuracy (%)")
        if np.isfinite(vals).all():
            ax.hlines(y, vals.min(1), vals.max(1), color="#afbfca", lw=1.8)
            for col, (marker, color, label) in enumerate(
                [
                    ("o", "#086b63", "Full score"),
                    ("s", "#c24e37", "Area removed"),
                    ("D", "#2c63a3", "Restored from pairs"),
                ]
            ):
                ax.scatter(
                    vals[:, col],
                    y,
                    c=color,
                    marker=marker,
                    s=45 if col != 2 else 32,
                    label=label,
                    edgecolors="white",
                    lw=0.6,
                    zorder=4 + col,
                )
    f.subplots_adjust(left=0.098, bottom=0.305, right=0.969, wspace=0.42, top=0.85)
    f.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        frameon=False,
        ncol=3,
        bbox_to_anchor=(0.5, -0.01),
    )
    f.savefig(NOTE / "ranking.pdf", bbox_inches="tight", pad_inches=0.045)
    plt.close(f)


if __name__ == "__main__":
    write_tables()
    figure()
