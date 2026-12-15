"""A fixed, prior-only history window. Query membership never forces the target in."""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import re

import numpy as np

from .prepare import DATA

WINDOWS = (100, 500, 2000)
MAIN = 500
EXPLICIT = re.compile(r"(?i)\b(?:reverts?|reverting|backout|cherry[- ]?pick|HASHREF|URLREF|EMAILREF)\b")


def year_start(y):
    return int(datetime(y, 1, 1, tzinfo=timezone.utc).timestamp())


def iso(ts):
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).date().isoformat()


def split(ts):
    if ts < year_start(2020):
        return "train"
    if ts < year_start(2021):
        return "gate"
    if ts < year_start(2022):
        return "validation"
    return "test"


def read_data(path=DATA):
    with gzip.open(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    return History(rows), digest


@dataclass(frozen=True)
class Case:
    row: int
    end: int
    distance: int   # One-based, or zero for no strictly prior match in this corpus.
    reason: str
    part: str


class History:
    def __init__(self, rows):
        self.time = np.array([int(r["timestamp"]) for r in rows], dtype=np.int64)
        self.sha = [r["sha"] for r in rows]
        self.subject = [r["subject"] for r in rows]
        self.paths = [r["path_terms"] for r in rows]
        self.links = [r["linked_sha"] for r in rows]
        self.lookup = {s: i for i, s in enumerate(self.sha)}
        if len(self.lookup) != len(rows) or np.any(np.diff(self.time) < 0):
            raise ValueError("Expected unique, chronologically ordered commits")

    def earlier(self, ts):
        # Exclude the entire tie group, even if the query SHA sorts after its target.
        return int(np.searchsorted(self.time, ts, side="left"))

    def cohort(self):
        used_targets, used_subjects = set(), set()
        counts = Counter()
        cases = []
        for i, target in enumerate(self.links):
            if not target:
                continue
            counts["linked_drm_fixes"] += 1
            title, ts = self.subject[i], self.time[i]
            key = " ".join(re.findall("[a-z0-9]+", title.lower()))
            end = self.earlier(ts)
            if ts < year_start(2015) or end < max(WINDOWS):
                counts["warmup"] += 1
            elif not key or EXPLICIT.search(title):
                counts["explicit_or_empty"] += 1
            elif target in used_targets:
                counts["repeated_target"] += 1
            elif key in used_subjects:
                counts["repeated_subject"] += 1
            else:
                j = self.lookup.get(target)
                if j is None:
                    distance, why = 0, "outside_corpus"
                elif j >= end:
                    distance, why = 0, "not_strictly_earlier"
                else:
                    distance, why = end - j, "prior"
                cases.append(Case(i, end, distance, why, split(ts)))
                used_targets.add(target)
                used_subjects.add(key)
        counts["included"] = len(cases)
        return cases, dict(counts)
