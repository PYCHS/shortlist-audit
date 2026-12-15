"""Replay a test query from its public fix ID and display candidate-level evidence."""
import argparse
import csv
import json

import numpy as np
from scipy.special import expit

from .history import MAIN, WINDOWS, read_data
from .model import FEATURES, Features, design, evidence, rank_of
from .run import DEFAULT


def inspect(prefix, window=MAIN, drop_prefix=False):
    model = json.loads((DEFAULT / "model.json").read_text(encoding="utf-8"))
    with (DEFAULT / "predictions.csv").open(encoding="utf-8", newline="") as f:
        matches = [r for r in csv.DictReader(f) if r["split"] == "test" and r["fix"].startswith(prefix)]
    if len(matches) != 1:
        raise ValueError("Enter a unique test fix SHA prefix from results/predictions.csv")
    record = matches[0]
    h, digest = read_data()
    if digest != model["data_sha256_uncompressed"]:
        raise ValueError("The history and saved model do not match")
    row = h.lookup[record["fix"]]
    end = h.earlier(h.time[row])
    panel = Features(h).panel(h.subject[row], h.time[row], window)
    w = np.array(model["weights"])
    if drop_prefix:
        w[FEATURES.index("prefix_match")] = 0.
    scores = panel @ w
    order = np.argsort(-scores, kind="stable")
    print(f"{record['date']}  {record['fix'][:12]}  {h.subject[row]}")
    print(f"Pool: {window} earlier DRM changes")
    if drop_prefix:
        print("Counterfactual: zero the prefix-match coefficient without retraining.")
    elif window == MAIN:
        x = evidence(panel, scores)[None, :]
        z = design(x, np.array(model["gate_center"]), np.array(model["gate_scale"]))
        p = float(expit(z @ np.array(model["beta_with_intercept"]))[0])
        print(f"Estimated Hit@5 {p:.3f}  |  cutoff {model['cutoff']:.3f}  |  "
              f"{'SHOW' if p >= model['cutoff'] else 'DEFER'}")
    print("Top five candidates before looking up the label")
    for i, j in enumerate(order[:5], start=1):
        k = end - 1 - j
        print(f"{i}. {h.sha[k][:12]}  {scores[j]:6.2f}  {h.subject[k]}")
    idx = h.lookup.get(record["target"])
    dist = end-idx if idx is not None and idx < end else 0
    rank = rank_of(scores, dist)
    print(f"Linked change {record['target'][:12]}  |  distance {dist or 'unavailable'}"
          f"  |  rank {rank or 'out of pool'}")
    if idx is not None:
        print(h.subject[idx])
    if rank:
        print("Feature contributions to the score of the linked change")
        for key, contribution in zip(FEATURES, panel[dist-1] * w):
            print(f"  {key:>16}  {contribution:+.3f}")
    if not drop_prefix and rank != int(record[f"rank_{window}"]):
        raise ValueError("Replay disagrees with stored result")
    return rank


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fix", help="unique test fix SHA prefix, e.g. 025654ae")
    p.add_argument("--window", type=int, choices=WINDOWS, default=MAIN)
    p.add_argument("--drop-prefix", action="store_true", help="zero one coefficient for diagnosis only")
    args = p.parse_args()
    inspect(args.fix, args.window, args.drop_prefix)
