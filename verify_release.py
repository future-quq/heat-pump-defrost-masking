"""Offline integrity check. Uses only the Python 3.12 standard library."""
from pathlib import Path
import csv
import hashlib
import re

ROOT = Path(__file__).resolve().parent


def inventory(path):
    entries = {}
    for line in path.read_text(encoding="utf8").splitlines():
        digest, key = line.split("  ", 1)
        if (key in entries or not re.fullmatch("[0-9a-f]{64}", digest)
                or not (ROOT / key).resolve().is_relative_to(ROOT)):
            raise ValueError(f"Invalid inventory entry {key}")
        entries[key] = digest
    if not entries:
        raise ValueError("Empty inventory")
    return entries


def verify(root=ROOT):
    current = inventory(root / "SHA256SUMS_RELEASE")
    for name, expected in current.items():
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch in {name}")
    archived = {}
    for manifest in (root / "provenance").glob("SHA256SUMS*"):
        for name, value in inventory(manifest).items():
            if name.startswith(("data/", "results/")) and name.endswith((".csv", ".csv.gz", ".sha256")):
                archived[name] = value
    if len(archived) != 52 or any(current.get(k) != v for k, v in archived.items()):
        raise ValueError("Missing or altered historical data product")
    with (root / "data/processed/defrost_events.csv").open(encoding="utf8", newline="") as f:
        events = list(csv.DictReader(f))
    positive = [r for r in events if float(r["del_def_kW"]) >= 0]
    counts = (len(events), len({r["event_id"] for r in events}), len({r["site"] for r in events}),
              len(positive), sum(float(r["hp_def_kW"]) < 0 for r in positive),
              sum(float(r["neg_s"]) > 0 for r in positive))
    if counts != (11266, 11266, 10, 8237, 7862, 1830):
        raise ValueError(f"Unexpected cohort or masking counts {counts}")
    return len(current), len(archived)


def main():
    files, products = verify()
    print(f"OK | {files} release files | {products} archived data products | "
          "11,266 events | 7,862 instantaneous sign reversals | 1,830 transient dips")


if __name__ == "__main__":
    main()
