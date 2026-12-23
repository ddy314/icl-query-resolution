"""Build a portable inventory for the archived run and the two PDF editions."""

import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    files = sorted(
        path
        for folder in (
            "attention",
            "reversal",
            "motion",
            "language",
            "mechanism",
            "decision",
        )
        for part in ("weights", "results")
        for path in (ROOT / folder / part).glob("*")
        if path.suffix in {".csv", ".json", ".pt", ".npz"}
    )
    files.append(ROOT / "language" / "models.json")
    files.extend(sorted((ROOT / "artifacts").glob("*.pdf")))
    assert sum(f.suffix == ".pt" for f in files) == 66
    manifest = ROOT / "SHA256SUMS"
    inventory = ROOT / "artifacts" / "inventory.csv"
    rows = 0
    with manifest.open("w") as checks, inventory.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("path", "bytes", "csv_rows"))
        for path in files:
            rel = path.relative_to(ROOT).as_posix()
            checksum = hashlib.sha256(path.read_bytes()).hexdigest()
            print(f"{checksum}  {rel}", file=checks)
            n = ""
            if path.suffix == ".csv":
                with path.open(newline="") as fp:
                    n = sum(1 for _ in csv.DictReader(fp))
                rows += n
            writer.writerow((rel, path.stat().st_size, n))
    print(f"{len(files)} files in SHA256SUMS, {rows} archived CSV records")


if __name__ == "__main__":
    main()
