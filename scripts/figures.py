"""Size all graphical elements in printer's points at the final double-column width."""

import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import (
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/figures"
sys.path.insert(0, str(ROOT / "decision/code"))
from bank_stats import cap, correct, costs, read

INK = "#132D3C"
DIM = "#496073"
FAINT = "#D5DFE2"
TEAL = "#00796F"
GREEN = "#BCE3D9"
MINT = "#E6F5F0"
FIRE = "#C24825"
SAND = "#FCE9DF"
GOLD = "#DF8B35"
BLUE = "#465BA4"
PALE = "#E9EDFA"
WHITE = "#ffffff"
Q = TEAL
M = BLUE
MODELS = ["qwen", "smol"]
font = (
    "Noto Sans"
    if any(f.name == "Noto Sans" for f in font_manager.fontManager.ttflist)
    else "DejaVu Sans"
)
mpl.rcParams.update(
    {
        "font.family": font,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "text.color": INK,
        "mathtext.fontset": "stix",
    }
)
W = 510


class Plate:
    def __init__(self, h):
        self.f = plt.figure(figsize=(W / 72, h / 72))
        self.a = self.f.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(h, 0))
        self.a.set_axis_off()

    def txt(self, x, y, s, c=INK, size=8, ha="left", bold=False, **kw):
        return self.a.text(
            x,
            y,
            s,
            ha=ha,
            va="center",
            color=c,
            size=size,
            fontweight="bold" if bold else "normal",
            zorder=8,
            **kw,
        )

    def line(self, x, y, col=FAINT, w=0.7, style="-", **kw):
        self.a.plot(
            x,
            y,
            lw=w,
            color=col,
            ls=style,
            solid_capstyle="round",
            solid_joinstyle="round",
            **kw,
        )

    def box(self, x, y, w, h, c, r=0, **kw):
        self.a.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={r}",
                facecolor=c,
                edgecolor="none",
                **kw,
            )
        )

    def dot(self, x, y, c, r=2.7, shape="o", **kw):
        self.a.scatter(
            x,
            y,
            s=(2 * r) ** 2,
            c=c,
            edgecolors=WHITE,
            linewidths=0.6,
            marker=shape,
            zorder=6,
            **kw,
        )

    def arrow(self, x, y, u, v, c=INK, bend=0, w=1.2, m=7, **kw):
        self.a.add_patch(
            FancyArrowPatch(
                (x, y),
                (u, v),
                arrowstyle="-|>",
                mutation_scale=m,
                connectionstyle=f"arc3,rad={bend}",
                lw=w,
                color=c,
                shrinkA=0,
                shrinkB=0,
                zorder=4,
                **kw,
            )
        )

    def title(self, x, k, t):
        self.txt(x, 7, k, TEAL, 9, bold=True)
        self.txt(x + 14, 7, t, INK, 9, bold=True)

    def finish(self, name):
        self.f.savefig(
            OUT / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None}
        )
        plt.close(self.f)


def frame(name):
    return pd.read_csv(ROOT / "mechanism/results" / f"{name}.csv")


def case(m, panel):
    return read(m, panel, "full")[1]


def overview():
    p = Plate(119)
    p.title(1, "A", "One loop, three starts")
    p.title(144, "B", "Which order wins?")
    p.title(328, "C", "Source order recovered")
    for x in (135, 318):
        p.line([x, x], [1, 114])
    xy = np.array([[16, 83], [44, 30], [72, 83]])
    p.a.add_patch(Polygon(xy, fc=MINT, ec="none"))
    for j, (x, y) in enumerate(xy):
        u, v = xy[(j + 1) % 3]
        p.arrow(x, y, u, v, TEAL, w=1.6, m=8)
    for x, y, l in [(20, 52, "A"), (68, 52, "B"), (44, 91, "C")]:
        p.txt(x, y, l, TEAL, 9, "center", True)
    for i, l in enumerate(["ABC", "BCA", "CAB"]):
        y = 38 + i * 19
        for j, ch in enumerate(l):
            if j == 0:
                p.box(86, y - 6, 11, 13, TEAL, 2)
            p.txt(91.5 + j * 11, y, ch, WHITE if j == 0 else INK, 8.3, "center", True)
    p.txt(65, 108, "Same signed area", DIM, 8, "center")
    for x, l, c in [(173, "Copy", FIRE), (218, "Lead", BLUE), (273, "Candidate", TEAL)]:
        p.txt(x, 30, l, c, 8, "center", True)
    for start, label, fill, c in [
        (145, "CAB", SAND, FIRE),
        (209, "L", PALE, BLUE),
        (245, "ABC", MINT, TEAL),
    ]:
        for j, ch in enumerate(label):
            x = start + j * 20
            p.box(x, 40, 18, 18, fill, 2)
            p.txt(x + 9, 49, ch, c, 9, "center", True)
    p.arrow(274, 61, 218, 61, TEAL, -0.42, 1.2, 7)
    p.arrow(295, 61, 153, 61, FIRE, -0.47, 1.35, 7, linestyle=(0, (2, 1.6)))
    for s in (-1, 1):
        p.line([219, 229], [94 - s * 4, 94 + s * 4], FIRE, 2.0, zorder=6)
    p.txt(229, 108, "Cut direct access to the copy", DIM, 8, "center")
    for j, (m, c, l, marker) in enumerate(
        zip(MODELS, [Q, M], ["Qwen", "SmolLM2"], ["o", "D"])
    ):
        p.dot(336 + 72 * j, 24, c, 3, marker)
        p.txt(343 + 72 * j, 24, l, c, 8, bold=True)
    dat = [case(m, "wiki") for m in MODELS]
    for i, (a, l) in enumerate(
        zip(["short", "copy", "copy_cut"], ["Short", "+ Lead & copy", "+ Cut"])
    ):
        y = 45 + 26 * i
        p.txt(328, y, l, INK, 7.65, bold=i == 2)
        p.line([387, 480], [y, y], FAINT, 0.6)
        for j, c in enumerate([Q, M]):
            v = 100 * correct(dat[j][a]).mean()
            x = 387 + 1.31 * v
            yy = y - 5 + 10 * j
            p.line([387, x], [yy, yy], c, 1.35)
            p.dot(x, yy, c, 2.65, "o" if not j else "D")
            p.txt(x + 5, yy, f"{v:.1f}%", c, 7.6, bold=True)
    p.finish("overview")


def decision():
    p = Plate(146)
    p.title(1, "A", "Cost of correcting the starting point")
    p.title(261, "B", "Which repairs require a new start?")
    p.line([249, 249], [1, 143])
    for y in [0.4, 0.6, 0.8, 1.0]:
        yp = 119 - 113 * (y - 0.3)
        p.line([28, 234], [yp, yp])
        p.txt(23, yp, f"{y:.0%}", DIM, 7.5, "right")
    for x in [0, 2, 4, 6, 8, 10]:
        xp = 28 + x * 20.6
        p.txt(xp, 126, str(x), DIM, 7.4, "center")
    p.txt(131, 139, "Mean budget per paragraph (nats²)", DIM, 7.8, "center")
    p.txt(2, 23, "Oracle accuracy on ACL short papers", DIM, 8)
    for m, c, l, k in zip(MODELS, [Q, M], ["Qwen", "SmolLM2"], [0, 1]):
        f = case(m, "acl")["copy"]
        cost = np.sort(costs(f))
        x = cost.cumsum() / len(f)
        y = np.arange(1, len(f) + 1) / len(f)
        ok = y >= cap(f).mean() - 1e-9
        p.line(
            28 + 20.6 * x[ok],
            119 - 113 * (y[ok] - 0.3),
            c,
            1.5,
            "-" if not k else (0, (3, 1.5)),
        )
        p.dot(28, 119 - 113 * (cap(f).mean() - 0.3), c, 2.6, "o" if not k else "D")
        p.line([116, 131], [91 + 13 * k] * 2, c, 1.6, "-" if not k else (0, (3, 1.5)))
        p.txt(136, 91 + 13 * k, l, c, 8, bold=True)
    p.txt(42, 112, "Area only", DIM, 7.6)
    p.arrow(40, 109, 31, 105, DIM, 0, 0.7, 5)
    p.box(262, 19, 10, 8, TEAL, 1)
    p.txt(276, 23, "New start required", INK, 7.8)
    p.box(379, 19, 10, 8, GREEN, 1)
    p.txt(393, 23, "Area could suffice", INK, 7.8)
    for i, (panel, m) in enumerate(
        [("wiki", "qwen"), ("wiki", "smol"), ("acl", "qwen"), ("acl", "smol")]
    ):
        v = case(m, panel)
        f, g = v["copy"], v["copy_cut"]
        n = (correct(g) > correct(f)).sum()
        a = (correct(g) > cap(f)).sum()
        y = 48 + i * 19 + 9 * (i >= 2)
        if i in [0, 2]:
            p.txt(
                262, y - 12, "WikiText" if not i else "ACL short", DIM, 7.7, bold=True
            )
        p.txt(262, y, "Qwen" if m == "qwen" else "SmolLM2", INK, 8)
        p.box(310, y - 6, n * 1.5, 12, GREEN, 1)
        p.box(310, y - 6, a * 1.5, 12, TEAL, 1)
        p.txt(306 + a * 1.5, y, str(a), WHITE, 7.8, "right", True)
        p.txt(315 + 1.5 * n, y, f"{n} fixed", INK, 7.65)
    p.txt(310, 138, "Number of newly correct continuations", DIM, 7.65)
    p.finish("decision")


def circuit():
    p = Plate(144)
    p.title(1, "A", "Two predecessors")
    p.title(140, "B", "Restore the direction")
    p.title(326, "C", "Remove one head term")
    for x in (131, 318):
        p.line([x, x], [1, 138])
    for y, fst, col, fill in [(41, "B", TEAL, MINT), (93, "A", BLUE, PALE)]:
        p.box(5, y - 10, 23, 20, fill, 2)
        p.txt(16, y, fst, col, 10, "center", True)
        p.arrow(30, y, 42, y, col, 0, 1.2, 7)
        p.box(45, y - 10, 22, 20, fill, 2)
        p.txt(56, y, "C", col, 10, "center", True)
        p.arrow(
            68, y, 89, 65 if y == 41 else 69, col, 0.18 if y == 41 else -0.18, 1.2, 7
        )
    p.txt(37, 21, "Pair inputs", DIM, 8, "center")
    p.txt(105, 68, r"$\frac{\Delta u}{3}$", INK, 16, "center")
    p.txt(64, 121, "Subtract states at C", DIM, 7.8, "center")
    p.txt(64, 133, "at matching offsets", DIM, 7.8, "center")
    for j, (name, x, labels, arms) in enumerate(
        [
            (
                "contrasts",
                140,
                ["Intact", "Remove", "Orthogonal", "Add pair", "Reverse pair"],
                ["clean", "cut", "orth", "restore", "negative"],
            ),
            (
                "route-contrasts",
                326,
                ["Intact", "Routing", "Value", "Joint", "All three"],
                ["clean", "routing", "value", "interaction", "attn"],
            ),
        ]
    ):
        df = frame(name).query(
            'signal=="within" and metric=="amp" and panel.str.startswith("acl")',
            engine="python",
        )
        for k, (m, l, c, s) in enumerate(
            zip(MODELS, ["Qwen", "SmolLM2"], [Q, M], ["o", "D"])
        ):
            p.dot(x + 5 + 66 * k, 22, c, 2.65, s)
            p.txt(x + 11 + 66 * k, 22, l, c, 7.5, bold=True)
        start = x + 76 if not j else x + 80
        sc = 29
        for tick in [0, 1, 2, 3] if not j else [-1, 0, 1, 2, 3]:
            xp = start + sc * tick
            p.line([xp, xp], [32, 121], DIM if tick == 0 else FAINT, 0.6)
            p.txt(xp, 132, str(tick), DIM, 7.5, "center")
        for i, (l, arm) in enumerate(zip(labels, arms)):
            y = 40 + 18.5 * i
            p.txt(x, y, l, INK, 7.7, bold=(i == 1))
            for k, (m, c, s) in enumerate(zip(MODELS, [Q, M], ["o", "D"])):
                r = df[(df.model == m) & (df.arm == arm)].iloc[0]
                ypos = y + 6 * k - 3
                p.line([start + sc * r.lo, start + sc * r.hi], [ypos, ypos], c, 1.1)
                p.dot(start + sc * r.value, ypos, c, 2.9, s)
    p.finish("circuit")


def signal():
    p = Plate(135)
    p.title(1, "A", "A closed fine path")
    p.title(162, "B", "Alternating share")
    p.title(321, "C", "Gain recovered by area")
    for x in [152, 311]:
        p.line([x, x], [1, 131])
    t = np.linspace(0, 1, 401)
    # Integral of a two-mode band. Separate lobes retain their orientation.
    x = 72 + 61 * np.sin(2 * np.pi * t)
    y = 66 - 35 * np.sin(3 * np.pi * t)
    for u, v, c in [(0, 200, TEAL), (200, 400, BLUE)]:
        p.line(x[u : v + 1], y[u : v + 1], c, 1.75)
        for q in [u + 16, u + 117]:
            p.arrow(x[q], y[q], x[q + 5], y[q + 5], c, 0, 1.2, 8)
    p.dot(x[0], y[0], INK, 3.1)
    p.txt(72, 21, "Two cosine modes", DIM, 7.65, "center")
    p.txt(72, 118, "Start = end", DIM, 8, "center", True)
    p.arrow(72, 94, 72, 73, INK, 0, 0.7, 5)
    target = pd.read_csv(ROOT / "reversal/results/target.csv")
    sector = pd.read_csv(ROOT / "reversal/results/sector.csv")
    frac = (
        sector.v_axial.sum()
        / sector[["v_axial", "v_odd", "v_scalar", "v_symmetric"]].sum().sum()
    )
    for i, (l, h, c) in enumerate(
        [
            ("Target innovation", target.target_axial.sum() / target.D.sum(), TEAL),
            ("Encoder response", frac, FIRE),
        ]
    ):
        yy = 33 + 44 * i
        p.txt(162, yy, l, INK, 7.7)
        p.txt(300, yy, f"{h:.1%}", c, 9, "right", True)
        p.box(162, yy + 11, 138, 11, "#E7ECEF", 1.3)
        p.box(162, yy + 11, 138 * h, 11, c, 1.3)
    p.txt(231, 119, "Share of squared variation", DIM, 7.55, "center")
    d = pd.read_csv(ROOT / "artifacts/tables/band-gain.csv")
    xx = 351 + np.arange(len(d)) * 35.6

    def yp(z):
        return 100 - 170 * (z - 0.55)

    for val in [0.6, 0.8, 1]:
        p.line([351, 494], [yp(val)] * 2)
        p.txt(346, yp(val), f"{val:.0%}", DIM, 7.4, "right")
    yy = yp(d.fraction.values)
    p.line(xx, yy, TEAL, 1.8)
    for j, (x, y) in enumerate(zip(xx, yy)):
        p.dot(x, y, TEAL, 3)
        p.txt(x, 106, f"{int(d.k[j])}", DIM, 7.5, "center")
        if j in [0, 4]:
            p.txt(x + 3, y - 11, f"{d.fraction[j]:.1%}", TEAL, 8, "center", True)
    p.txt(422, 124, "Coarse modes per axis", DIM, 7.8, "center")
    p.finish("signal")


def dynamics():
    p = Plate(157)
    p.title(1, "A", "Six paired training runs")
    p.title(256, "B", "Hidden edit after block three")
    p.line([243, 243], [2, 153])
    df = pd.read_csv(ROOT / "artifacts/tables/continuation.csv")
    col = {
        61: "#9C5921",
        251: "#B25136",
        701: "#CC8541",
        103: TEAL,
        419: BLUE,
        953: "#287F9A",
    }

    def yp(t):
        return 103 - 1.23 * t

    p.box(26, yp(0), 188, yp(-23) - yp(0), MINT)
    for t in [60, 40, 20, 0, -20]:
        p.line([26, 214], [yp(t)] * 2, INK if t == 0 else FAINT, 0.6)
        p.txt(21, yp(t), str(t).replace("-", "−"), DIM, 7.45, "right")
    for step in sorted(df.step.unique()):
        p.txt(26 + 0.0195 * step, 138, f"{step:,}", DIM, 7.35, "center")
    for s, g in df.groupby("seed"):
        xx = 26 + 0.0195 * g.step.to_numpy()
        yy = yp(g.gap.to_numpy() * 1000)
        p.line(xx, yy, col[s], 1.35)
        p.dot(xx[-1], yy[-1], col[s], 2.5)
        y = yy[-1] + {61: 0, 251: 3, 701: -3, 103: -3, 419: 1, 953: 2}[s]
        p.txt(219, y, str(s), col[s], 7.35, bold=True)
    p.txt(3, 19, "Fine − coarse risk  (× 1,000)", DIM, 7.8)
    p.txt(121, 151, "Additional updates", DIM, 7.8, "center")
    p.txt(44, 120, "Fine wins", TEAL, 7.6, bold=True)
    cf = frame("confirm-summary").query('metric=="gap"')
    xp = lambda v: 449 + 6.45 * v
    for i, (l, c, s) in enumerate(
        zip(
            ["Intact", "Orthogonal control", "Removal"],
            [TEAL, BLUE, FIRE],
            ["o", "D", "s"],
        )
    ):
        x = [261, 324, 432][i]
        p.dot(x, 23, c, 2.9, s)
        p.txt(x + 6, 23, l, c, 7.65, bold=True)
    p.box(xp(-22), 34, xp(0) - xp(-22), 98, MINT)
    for tick in [-20, -15, -10, -5, 0, 5]:
        x = xp(tick)
        p.line([x, x], [34, 132], INK if tick == 0 else "#CBDDD8", 0.7)
        p.txt(x, 138, str(tick).replace("-", "−"), DIM, 7.5, "center")
    for i, seed in enumerate(["103", "419", "953"]):
        y = 51 + i * 32
        p.txt(258, y, "Seed " + seed, INK, 7.85, bold=True)
        for j, (a, c, s) in enumerate(
            zip(["clean", "orth3", "cut3"], [TEAL, BLUE, FIRE], ["o", "D", "s"])
        ):
            r = cf[(cf.seed == seed) & (cf.arm == a)].iloc[0]
            z = y + 7.25 * (j - 1)
            p.line([xp(r.lo * 1000), xp(r.hi * 1000)], [z, z], c, 1.3)
            p.dot(xp(r.value * 1000), z, c, 2.85, s)
    p.txt(403, 151, "Fine − coarse risk  (× 1,000)", DIM, 7.8, "center")
    p.finish("dynamics")


def margins():
    p = Plate(153)
    p.f.set_size_inches(248 / 72, 153 / 72)
    p.a.set_xlim(0, 248)
    from bank_stats import signed

    ix, d = read("qwen", "acl", "full")
    f, g = d["copy"], d["copy_cut"]
    h = f + signed(g - f)
    xp = lambda a: 96 + 7.0 * a
    yp = lambda a: 94 - 3.55 * a
    p.box(xp(0), yp(20), 140, 71, MINT)
    for y in [-10, 0, 10, 20]:
        p.line([xp(-9), xp(20)], [yp(y)] * 2, DIM if not y else FAINT, 0.62)
        p.txt(29, yp(y), str(y).replace("-", "−"), DIM, 7, "right")
    for x in [-5, 0, 5, 10, 15, 20]:
        p.line([xp(x)] * 2, [yp(-11), yp(20)], DIM if not x else FAINT, 0.6)
        p.txt(xp(x), 138, str(x).replace("-", "−"), DIM, 7, "center")
    p.txt(131, 149, "Margin over cyclic shifts (nats)", DIM, 7.65, "center")
    p.txt(7, 78, "Margin over reversals (nats)", DIM, 7.65, "center", rotation=90)
    p.txt(157, 37, "Source wins", TEAL, 7.8, "center", True)
    for x, label, m in [
        (15, "Copy", "o"),
        (77, "Area alone", "D"),
        (169, "Full cut", "s"),
    ]:
        p.dot(x, 8, INK, 2.8, m)
        p.txt(x + 7, 8, label, INK, 7.8, bold=True)
    for idx, c in [(3, FIRE), (6, BLUE)]:
        i = np.where(ix.row.values == idx)[0][0]
        a, b, t = [
            (xp(z[i, 0] - max(z[i, [3, 4]])), yp(z[i, 0] - max(z[i, [1, 2, 5]])))
            for z in [f, h, g]
        ]
        p.arrow(*a, b[0], b[1] + 3, c, 0, 1.3, 6)
        p.line([b[0], t[0]], [b[1], t[1]], c, 1, (0, (2.2, 1.7)))
        for (x, y), s in zip([a, b, t], ["o", "D", "s"]):
            p.dot(x, y, c, 3.1, s)
        p.txt(a[0] + 6, a[1], f"#{idx}", c, 7.7, bold=True)
    p.finish("margins")


def table():
    cols = [case(m, panel) for panel in ["wiki", "acl"] for m in MODELS]
    with (OUT / "bank.tex").open("w") as f:
        for arm, l in [
            ("short", "Short"),
            ("lead", "Lead"),
            ("copy", "Lead + copy"),
            ("copy_cut", r"\textbf{Copy cut}"),
            ("other", "Lead + other"),
            ("other_cut", "Other cut"),
            ("advantage", "Gain (pp)"),
        ]:
            if arm in ["copy", "other", "advantage"]:
                print(r"\midrule", file=f)
            vals = []
            for d in cols:
                v = (
                    correct(d[arm])
                    if arm != "advantage"
                    else correct(d["copy_cut"]) - correct(d["short"])
                )
                num = f"{100 * v.mean():.1f}"
                if arm == "advantage":
                    num = "+" + num
                if arm == "copy_cut":
                    num = r"\textbf{" + num + "}"
                vals.append(num)
            print(" & ".join([l] + vals) + r" \\", file=f)


if __name__ == "__main__":
    overview()
    margins()
    decision()
    circuit()
    signal()
    dynamics()
    table()
