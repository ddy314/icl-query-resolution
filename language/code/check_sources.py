"""Optional cross-check against the pinned source texts, without model inference."""

import csv
from pathlib import Path

from cases import abstracts, paragraphs, sentiment
from holdout import samples


def main():
    panels = paragraphs()
    panels.update(
        acl4=abstracts(4),
        gap=abstracts(5),
        acl8=abstracts(8),
        sst=list(sentiment()),
        heldout=list(samples()),
    )
    for key, rows in panels.items():
        file = Path(__file__).resolve().parents[1] / "results" / f"qwen-{key}.csv"
        with file.open() as source:
            ids = list(dict.fromkeys(int(r["row"]) for r in csv.DictReader(source)))
        assert [r[0] for r in rows] == ids
        print(key, len(rows))
    old = {t for _, t, _, _ in panels["sst"]} | {
        t for _, _, _, demo in panels["sst"] for _, t, _ in demo
    }
    new = [t for _, t, _, _, _ in panels["heldout"]] + [
        t for _, _, _, demo, _ in panels["heldout"] for _, t, _ in demo
    ]
    assert len(set(new)) == len(new) and not set(new) & old
    first_four = {
        tuple(t[2][:4]) for key in ("acl4", "gap", "acl8") for t in panels[key]
    }
    assert len(first_four) == 640
    print(
        "All indexed sources checked, ACL openings and held-out SST texts are distinct."
    )


if __name__ == "__main__":
    main()
