"""Deterministic fixed examples. Save only source row indices and numerical scores."""

import hashlib
import random
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT.parent / "tmp" / "llm" / "data"
SOURCES = {
    "wiki-test": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    "wiki-validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    "sst-train": "c7921283b75a42e685f50edecb96798607ea0fcbfd0739ee8975f22c12d55f09",
    "sst-validation": "fb00fe008f6828f86ba2beda8415a4cf5da0c884f21c5f238c87131b5aa19529",
}


def source(name):
    f = CACHE / (name + ".parquet")
    assert hashlib.sha256(f.read_bytes()).hexdigest() == SOURCES[name]
    return pq.read_table(f).to_pylist()


def clean(x):
    x = re.sub(r" @([,.-])@ ", r"\1", x.strip())
    x = re.sub(r" ([.,:;?!%)])", r"\1", x)
    return re.sub(r"\( ", "(", x).replace(" 's ", "'s ")


def wiki(split, n=4, skip=()):
    text = source("wiki-" + split)
    doc = 0
    candidates = []
    for idx, row in enumerate(text):
        s = row["text"].strip()
        if s.startswith("=") and s.count("=") == 2:
            doc += 1
        if idx in skip or not s or s.startswith("=") or not doc:
            continue
        chunks = re.split(r" (?<=[.?!] )(?=[A-Z0-9])", s)[:n]
        if len(chunks) != n or min(len(t.split()) for t in chunks) < 5:
            continue
        if not chunks[-1].endswith((".", "!", "?")):
            continue
        if sum(len(t.split()) for t in chunks) > 25 * n:
            continue
        if any(
            re.search(r"(?:\b[A-Z]|Mr|Ms|Mrs|Dr|St|Jr|Sr|Prof|No)\.$", t)
            for t in chunks
        ):
            continue
        if len(set(chunks)) != n:
            continue
        candidates.append((idx, doc, [clean(t) for t in chunks]))
    rng = random.Random(76256 + n)
    rng.shuffle(candidates)
    # Limit concentration in any one document.
    used = {}
    for row in candidates:
        i, d, _ = row
        if used.get(d, 0) >= (1 if n == 5 else 6):
            continue
        used[d] = used.get(d, 0) + 1
        yield row


def paragraphs():
    val = list(wiki("validation"))[:48]
    test = list(wiki("test"))[:192]
    five = list(wiki("test", 5, {row[0] for row in test}))[:40]
    return {"dev4": val, "test4": test, "test5": five}


def sentiment():
    rng = random.Random(431790)
    pools = [[], []]
    seen = set()
    for i, r in enumerate(source("sst-train")):
        s = r["sentence"].strip()
        if 5 <= len(s.split()) <= 15 and s.endswith((".", "!", "?")) and s not in seen:
            pools[r["label"]].append((i, clean(s), r["label"]))
            seen.add(s)
    validation = source("sst-validation")
    for a in pools:
        rng.shuffle(a)
    queries = []
    for label in (0, 1):
        q = [
            (i, clean(r["sentence"]), label)
            for i, r in enumerate(validation)
            if r["label"] == label
            and 5 <= len(r["sentence"].split()) <= 30
            and r["sentence"].strip() not in seen
        ]
        queries.extend(rng.sample(q, 64))
    rng.shuffle(queries)
    for i, s, y in queries:
        examples = [pools[j].pop() for j in (0, 0, 1, 1)]
        rng.shuffle(examples)
        yield (i, s, y, examples)


if __name__ == "__main__":
    for k, v in paragraphs().items():
        print(k, len(v), len({d for _, d, _ in v}))
    ss = list(sentiment())
    print("sst", len(ss), len({idx for _, _, _, d in ss for idx, _, _ in d}))


def abstracts(n=4):
    import xml.etree.ElementTree as et

    f = CACHE / "2025.acl.xml"
    assert (
        hashlib.sha256(f.read_bytes()).hexdigest()
        == "2471f9b19050e72d4d2291a2d7409f6c0b87cbc261a07be525101ef55882056d"
    )
    rows = []
    for item in et.parse(f).findall('./volume[@id="long"]/paper'):
        if item.find("abstract") is None:
            continue
        t = "".join(item.find("abstract").itertext())
        sentences = re.split(r"(?<=[.?!])\s+(?=[A-Z])", t)[:n]
        if len(sentences) != n or not sentences[-1].endswith((".", "!", "?")):
            continue
        if (
            min(len(u.split()) for u in sentences) < 6
            or sum(len(u.split()) for u in sentences) > 24 * n
        ):
            continue
        if any(
            "http" in u or u.endswith(("e.g.", "i.e.", "et al.")) for u in sentences
        ):
            continue
        idx = int(item.attrib["id"])
        rows.append((idx, idx, sentences))
    random.Random(1936217).shuffle(rows)
    if n == 4:
        return rows[:128]
    assert n in (5, 8)
    excluded = {x[0] for x in abstracts(4)}
    if n == 8:
        excluded.update(x[0] for x in abstracts(5))
    return [x for x in rows if x[0] not in excluded][:256]
