"""Post-hoc diagnostic. Change one score coefficient and keep all other weights fixed."""
import csv
import json

import numpy as np

from .history import MAIN, read_data
from .metrics import paired_month_ci, summarize
from .model import FEATURES, Features, rank_of
from .run import DEFAULT, hit, write_json


def main():
    h, digest = read_data()
    model = json.loads((DEFAULT / "model.json").read_text(encoding="utf-8"))
    assert digest == model["data_sha256_uncompressed"]
    feat = Features(h)
    w = np.array(model["weights"])
    w[FEATURES.index("prefix_match")] = 0.
    with (DEFAULT / "predictions.csv").open(encoding="utf-8", newline="") as src:
        rows = [r for r in csv.DictReader(src) if r["split"] != "gate"]
    result = {}
    for split in ("validation", "test"):
        a, b, dates = [], [], []
        for row in rows:
            if row["split"] != split:
                continue
            i = h.lookup[row["fix"]]
            panel = feat.panel(h.subject[i], h.time[i], MAIN)
            rank = rank_of(panel @ w, int(row["distance"]))
            a.append(int(row["rank_500"]))
            b.append(rank)
            dates.append(row["date"][:7])
            if row["fix"].startswith("751a9d69"):
                result["example"] = {"id": row["fix"], "original": a[-1], "without_prefix": rank}
        va = hit(np.array(a)).astype(int)
        vb = hit(np.array(b)).astype(int)
        result[split] = {"baseline": summarize(a, MAIN), "without_prefix": summarize(b, MAIN),
                         "wins": int((vb > va).sum()), "losses": int((vb < va).sum()),
                         "delta": float((vb-va).mean()), "ci95": paired_month_ci(vb, va, dates)}
    write_json(DEFAULT / "prefix_check.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
