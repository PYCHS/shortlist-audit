"""Run the full temporal replay and export per-case predictions and aggregate results."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .history import MAIN, WINDOWS, iso, read_data
from .metrics import gate_stats, paired_month_ci, risk_curve, summarize
from .model import (FEATURES, GATE_FEATURES, Features, choice_loss, design, evidence,
                    fit, gate_loss, rank_of)

RANK_L2 = 0.001
GATE_L2 = 0.03
FRACTION = 0.25
DEFAULT = Path(__file__).resolve().parents[1] / "results"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def hit(ranks):
    return (ranks > 0) & (ranks <= 5)


def rankers(cases, h, feat):
    learn = [c for c in cases if c.part == "train" and 0 < c.distance <= MAIN]
    panels = np.stack([feat.panel(h.subject[c.row], h.time[c.row], MAIN) for c in learn])
    target = np.array([c.distance-1 for c in learn])
    weights = fit(choice_loss, panels, target, RANK_L2)
    no_time = fit(choice_loss, panels[:, :, :-2].copy(), target, RANK_L2)
    return weights, no_time, len(learn)


def replay(cases, h, feat, weights, no_time):
    """Only the metric code receives the target distance, after all scores are computed."""
    records, signals = [], []
    for c in cases:
        if c.part == "train":
            continue
        i = c.row
        full = feat.panel(h.subject[i], h.time[i], max(WINDOWS))
        scores = full @ weights
        panel = full[:MAIN]
        main_scores = scores[:MAIN]
        signals.append(evidence(panel, main_scores))
        rec = {"split": c.part, "date": iso(h.time[i]), "fix": h.sha[i],
               "target": h.links[i], "distance": c.distance, "status": c.reason}
        rec["recent"] = c.distance if 0 < c.distance <= MAIN else 0
        rec["tfidf"] = rank_of(panel[:, 0], c.distance)
        rec["no_time"] = rank_of(panel[:, :-2] @ no_time, c.distance)
        for w in WINDOWS:
            rec[f"rank_{w}"] = rank_of(scores[:w], c.distance)
        top = np.argsort(-main_scores, kind="stable")[:5]
        rec["top5"] = " ".join(h.sha[c.end-1-j] for j in top)
        records.append(rec)
    return records, np.stack(signals)


def gate_evaluation(r, probs, idx, threshold, constant, raw):
    y = hit(r[idx]).astype(float)
    p = probs[idx]
    result = gate_stats(r[idx], p >= threshold)
    result["brier_gate"] = float(np.mean((p-y)**2))
    result["brier_constant"] = float(np.mean((constant-y)**2))
    result["brier_conditional_mass"] = float(np.mean((raw[idx]-y)**2))
    result["mean_confidence"] = float(p.mean())
    result["base_rate"] = float(y.mean())
    return result


def run(out=DEFAULT):
    h, digest = read_data()
    cases, exclusions = h.cohort()
    print(f"Indexing {len(h.sha):,} changes for {len(cases):,} queries", flush=True)
    feat = Features(h)
    weights, no_time, n_fit = rankers(cases, h, feat)
    rows, x = replay(cases, h, feat, weights, no_time)
    parts = np.array([r["split"] for r in rows])
    train_gate, val, test = [parts == key for key in ("gate", "validation", "test")]
    center, spread = x[train_gate].mean(0), x[train_gate].std(0)
    spread[spread < 1e-10] = 1.
    z = design(x, center, spread)
    ranks = np.array([r[f"rank_{MAIN}"] for r in rows])
    y_gate = hit(ranks[train_gate]).astype(float)
    beta = fit(gate_loss, z[train_gate], y_gate, GATE_L2)
    probability = expit(z @ beta)
    threshold = float(np.quantile(probability[val], 1-FRACTION))
    for r, prob, raw in zip(rows, probability, x[:, 0]):
        r.update(conditional_mass=round(float(raw), 9), confidence=round(float(prob), 9),
                 show=int(prob >= threshold))
    test_rows = [r for r in rows if r["split"] == "test"]
    months = [r["date"][:7] for r in test_rows]
    def column(key):
        return np.array([r[key] for r in test_rows])

    report = {
        "data_sha256_uncompressed": digest, "commits": len(h.sha),
        "history_start": iso(h.time[0]), "history_end": iso(h.time[-1]),
        "filters": exclusions, "split_n": dict(Counter(c.part for c in cases)),
        "ranker_fit_in_pool": n_fit, "test_months": len(set(months)),
        "test_start": test_rows[0]["date"], "test_end": test_rows[-1]["date"],
        "test_target_status": dict(Counter(r["status"] for r in test_rows)),
        "test": {k: summarize(column(k), MAIN) for k in ("recent", "tfidf", "no_time")},
        "windows": {str(w): summarize(column(f"rank_{w}"), w) for w in WINDOWS},
        "comparisons": {},
        "gate": {name: gate_evaluation(ranks, probability, ix, threshold, y_gate.mean(), x[:, 0])
                 for name, ix in (("validation", val), ("test", test))},
    }
    for k in ("tfidf", "recent", "no_time", "rank_100", "rank_2000"):
        a, b = hit(ranks[test]).astype(int), hit(column(k)).astype(int)
        report["comparisons"][f"main_minus_{k}"] = {
            "delta": float((a-b).mean()), "ci95": paired_month_ci(a, b, months),
            "wins": int((a>b).sum()), "losses": int((a<b).sum())}
    model = {"main_window": MAIN, "rank_features": FEATURES, "weights": weights.tolist(),
             "ablation_weights": no_time.tolist(), "gate_features": GATE_FEATURES,
             "gate_center": center.tolist(), "gate_scale": spread.tolist(),
             "beta_with_intercept": beta.tolist(), "cutoff": threshold,
             "rank_l2": RANK_L2, "gate_l2": GATE_L2, "target_validation_coverage": FRACTION,
             "gate_training_hit5": float(y_gate.mean()), "data_sha256_uncompressed": digest}
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "predictions.csv", rows)
    write_csv(out / "risk_coverage.csv", risk_curve(ranks[test], probability[test]))
    write_json(out / "summary.json", report)
    write_json(out / "model.json", model)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT)
    run(p.parse_args().out)
