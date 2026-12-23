"""Pin raw public datasets, checking bytes before installing to the ignored cache."""

import os
import subprocess
from hashlib import sha256

from cases import CACHE, SOURCES

WIKI = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1"
SST = "https://huggingface.co/datasets/stanfordnlp/sst2/resolve/8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb/data"
ACL = "https://raw.githubusercontent.com/acl-org/acl-anthology/61f318d119c2d7be7dc3c5ac52e9012f0d304db5/data/xml/2025.acl.xml"


def fetch(url, name, want):
    file = CACHE / name
    if file.is_file() and sha256(file.read_bytes()).hexdigest() == want:
        return
    tmp = file.with_suffix(".part")
    subprocess.run(["curl", "-fLsS", "--retry", "3", "-o", str(tmp), url], check=True)
    if sha256(tmp.read_bytes()).hexdigest() != want:
        raise ValueError(f"Failed checksum for {url}")
    os.replace(tmp, file)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    for name, sha in SOURCES.items():
        key, split = name.split("-")
        url = (WIKI if key == "wiki" else SST) + "/" + split + "-00000-of-00001.parquet"
        fetch(url, name + ".parquet", sha)
    fetch(
        ACL,
        "2025.acl.xml",
        "2471f9b19050e72d4d2291a2d7409f6c0b87cbc261a07be525101ef55882056d",
    )
