"""Audit pre-existing predictions against the raw source messages, never used to score."""
import argparse
from collections import Counter
import csv
from email.utils import parsedate_to_datetime
import gzip
import json
from pathlib import Path
import re

import numpy as np

from .history import read_data, MAIN, WINDOWS
from .metrics import gate_stats, summarize
from .prepare import COMMITS, obtain
from .run import DEFAULT, write_json

FIXES = re.compile(r"(?im)^\s*Fixes\s*:\s*(?:commit\s+)?([0-9a-f]{6,40})\b")


def validate(raw, out):
    h, data_hash = read_data()
    cases, _ = h.cohort()
    by_id = {h.sha[c.row]: c for c in cases}
    counts = Counter()
    strict = set()
    with gzip.open(obtain(raw, COMMITS), "rb") as src:
        for line in src:
            if b"drivers/gpu/drm/" not in line:
                continue
            obj = json.loads(line)
            d = obj["data"]
            fix = d["commit"]
            if fix in h.lookup:
                if parsedate_to_datetime(d["CommitDate"]).timestamp() != h.time[h.lookup[fix]]:
                    raise ValueError(f"Commit time disagreement for {fix}")
                counts["timestamps_checked"] += 1
            if fix not in by_id:
                continue
            c = by_id[fix]
            target = h.links[c.row]
            refs = FIXES.findall(d["message"])
            matched = any(target.startswith(s.lower()) for s in refs)
            counts["all_references_matched"] += int(matched)
            if c.part != "test":
                continue
            counts["test_checked"] += 1
            counts["test_matched"] += int(matched)
            counts["test_multiple_trailers"] += int(len(refs) > 1)
            same = target in h.lookup and h.subject[h.lookup[target]].lower() == h.subject[c.row].lower()
            counts["test_same_subject"] += int(same)
            if matched and len(refs) == 1 and target in h.lookup and not same:
                strict.add(fix)
    if counts["timestamps_checked"] != len(h.sha) or counts["test_checked"] != sum(c.part=="test" for c in cases):
        raise ValueError("Incomplete source scan")
    with (out / "predictions.csv").open(encoding="utf-8", newline="") as f:
        results = [r for r in csv.DictReader(f) if r["split"] == "test" and r["fix"] in strict]
    assert len(strict) == len(results)
    def ranks(k):
        return np.array([int(r[k]) for r in results])
    report = {"data_sha256_uncompressed": data_hash, "counts": dict(counts),
              "strict_test": {str(w): summarize(ranks(f"rank_{w}"), w) for w in WINDOWS},
              "strict_tfidf": summarize(ranks("tfidf"), MAIN),
              "strict_gate": gate_stats(ranks(f"rank_{MAIN}"), ranks("show").astype(bool))}
    write_json(out / "source_audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("raw"))
    p.add_argument("--out", type=Path, default=DEFAULT)
    args = p.parse_args()
    validate(args.raw, args.out)
