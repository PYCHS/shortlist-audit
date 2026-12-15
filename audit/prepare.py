"""Rebuild the small, attributed DRM extract from the two original archives."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
from urllib.request import urlopen

BASE = "https://zenodo.org/records/10654193/files/"
LABELS = "bfc_bic.csv"
COMMITS = "linux-commits-2023-11-12.json.gz"
MD5 = {LABELS: "e85485df0fb2dd79810190d75f7b5995", COMMITS: "d144024c1f612460d924c387f4f44085"}
DATA = Path(__file__).resolve().parents[1] / "data" / "drm.csv.gz"
DRM = "drivers/gpu/drm/"
HASH = re.compile(r"(?i)\b[0-9a-f]{7,40}\b")
EMAIL = re.compile(r"\S+@\S+")
URL = re.compile(r"https?://\S+")


def check(file):
    with file.open("rb") as f:
        digest = hashlib.file_digest(f, "md5").hexdigest()
    if digest != MD5[file.name.removesuffix(".part")]:
        raise ValueError(f"Source checksum mismatch for {file}. Re-download the archive.")


def obtain(raw, name):
    dest = raw / name
    if not dest.exists():
        raw.mkdir(parents=True, exist_ok=True)
        temp = raw / (name + ".part")
        with urlopen(BASE + name + "?download=1", timeout=120) as src, temp.open("wb") as out:
            shutil.copyfileobj(src, out)
        check(temp)
        temp.replace(dest)
    else:
        check(dest)
    return dest


def select(raw):
    with obtain(raw, LABELS).open(encoding="utf-8", newline="") as f:
        pairs = [(r["BFC_hash"], r["BIC_hash"]) for r in csv.DictReader(f)]
    links = dict(pairs)
    assert len(links) == len(pairs) == 90760
    rows = []
    with gzip.open(obtain(raw, COMMITS), "rb") as archive:
        for line in archive:
            if b'drivers/gpu/drm/' not in line:
                continue
            obj = json.loads(line)
            d = obj["data"]
            if len(d.get("parents", [])) != 1:
                continue
            paths = [f.get("file", "") for f in d.get("files", [])]
            paths = [p[len(DRM):] for p in paths if p.startswith(DRM)]
            if not paths:
                continue
            sha = d["commit"]
            title = (d.get("message") or "").strip().partition("\n")[0].strip()
            # Store a marker, never a commit reference, in the searchable subject.
            title = HASH.sub(" HASHREF ", URL.sub(" URLREF ", EMAIL.sub(" EMAILREF ", title)))
            # Store only unique path vocabulary, no author, body, diff, or e-mail fields.
            terms = sorted({w for p in paths for w in re.findall("[a-z0-9]{2,}", p.lower())})
            rows.append((int(obj["updated_on"]), sha, title, " ".join(terms), links.get(sha, "")))
    rows.sort()
    if len({x[1] for x in rows}) != len(rows):
        raise ValueError("Unexpected duplicate commit ID")
    return rows


def write(rows, file):
    file.parent.mkdir(exist_ok=True, parents=True)
    with file.open("wb") as dest, gzip.GzipFile(filename="", fileobj=dest, mode="wb", mtime=0) as g:
        with io.TextIOWrapper(g, encoding="utf-8", newline="") as out:
            w = csv.writer(out, lineterminator="\n")
            w.writerow(("timestamp", "sha", "subject", "path_terms", "linked_sha"))
            w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("raw"))
    p.add_argument("--out", type=Path, default=DATA)
    args = p.parse_args()
    records = select(args.raw)
    write(records, args.out)
    print(f"{len(records):,} commits, {sum(bool(r[4]) for r in records):,} linked fixes")
