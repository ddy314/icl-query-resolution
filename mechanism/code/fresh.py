"""Disjoint validation and transfer panels."""

import random
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "language" / "code"))
from cases import CACHE, abstracts, paragraphs


def novel(offset=0, count=128):
    prev = sum((abstracts(n) for n in [4, 5, 8]), [])
    used = {idx for idx, _, _ in prev}
    seen = {tuple(blocks[:3]) for _, _, blocks in prev}
    assert len(used) == 640
    rows = []
    for item in ET.parse(CACHE / "2025.acl.xml").findall('./volume[@id="long"]/paper'):
        idx = int(item.attrib["id"])
        if idx in used or item.find("abstract") is None:
            continue
        text = "".join(item.find("abstract").itertext())
        blocks = re.split(r"(?<=[.?!])\s+(?=[A-Z])", text)[:4]
        if len(blocks) != 4 or not blocks[-1].endswith((".", "!", "?")):
            continue
        if (
            min(len(t.split()) for t in blocks) < 6
            or sum(len(t.split()) for t in blocks) > 96
        ):
            continue
        if any("http" in z or z.endswith(("e.g.", "i.e.", "et al.")) for z in blocks):
            continue
        if tuple(blocks[:3]) in seen:
            continue
        seen.add(tuple(blocks[:3]))
        rows.append((idx, idx, blocks))
    random.Random(629671).shuffle(rows)
    assert len(rows) >= offset + count
    return rows[offset : offset + count]


def fresh(panel):
    if panel == "acl":
        return novel()
    if panel == "wiki":
        return paragraphs()["test4"][96:]
    if panel == "dev":
        return paragraphs()["dev4"]
    raise ValueError(panel)
