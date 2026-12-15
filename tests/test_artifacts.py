"""Cross-check the checked-in benchmark without fitting or downloading anything."""
import csv
import json
import unittest

from audit.history import read_data, iso
from audit.run import DEFAULT


class SnapshotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h, cls.digest = read_data()
        cls.cases, _ = cls.h.cohort()
        with (DEFAULT / "predictions.csv").open(encoding="utf-8", newline="") as src:
            cls.rows = list(csv.DictReader(src))
        cls.report = json.loads((DEFAULT / "summary.json").read_text(encoding="utf-8"))
        cls.model = json.loads((DEFAULT / "model.json").read_text(encoding="utf-8"))

    def test_fingerprint_and_splits(self):
        self.assertEqual(self.digest, self.report["data_sha256_uncompressed"])
        self.assertEqual(self.digest, self.model["data_sha256_uncompressed"])
        self.assertEqual(len({self.h.links[c.row] for c in self.cases}), len(self.cases))
        self.assertEqual([r["fix"] for r in self.rows],
                         [self.h.sha[c.row] for c in self.cases if c.part != "train"])

    def test_every_shortlist_is_valid(self):
        for r in self.rows:
            i = self.h.lookup[r["fix"]]
            self.assertEqual(iso(self.h.time[i]), r["date"])
            end = self.h.earlier(self.h.time[i])
            ids = r["top5"].split()
            self.assertEqual(len(set(ids)), 5)
            for sha in ids:
                self.assertTrue(end-500 <= self.h.lookup[sha] < end)
            pos = ids.index(r["target"])+1 if r["target"] in ids else None
            self.assertEqual(pos, int(r["rank_500"]) if 0 < int(r["rank_500"]) <= 5 else None)
            self.assertEqual(int(r["show"]), int(float(r["confidence"]) >= self.model["cutoff"]))

    def test_headline_counts_from_raw_ranks(self):
        test = [r for r in self.rows if r["split"] == "test"]
        for w in self.report["windows"]:
            ranks = [int(r["rank_"+w]) for r in test]
            report = self.report["windows"][w]
            self.assertEqual(report["n"], len(test))
            self.assertEqual(report["in_pool"], sum(rank > 0 for rank in ranks))
            self.assertEqual(report["hits"], sum(0 < rank <= 5 for rank in ranks))
        shown = [r for r in test if int(r["show"])]
        self.assertEqual(self.report["gate"]["test"]["shown"], len(shown))
        self.assertEqual(self.report["gate"]["test"]["hits"],
                         sum(r["target"] in r["top5"].split() for r in shown))
