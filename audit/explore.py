"""Build a stand-alone HTML explorer from saved predictions. No server required."""
import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ("025654ae4291", "751a9d69b1")
WINDOWS = (100, 500, 2000)


def payload():
    directory = ROOT / "results"
    model = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    with (directory / "predictions.csv").open(encoding="utf-8", newline="") as file:
        test = [r for r in csv.DictReader(file) if r["split"] == "test"]
    if model["main_window"] != 500 or not test:
        raise ValueError("Expected a completed 500-commit study")
    pool = {}
    for w in WINDOWS:
        ranks = [int(r[f"rank_{w}"]) for r in test]
        pool[w] = [sum(r > 0 for r in ranks), sum(0 < r <= 5 for r in ranks)]
    # Use the saved decisions at the original threshold. Exported scores are rounded.
    gate = [[float(r["confidence"]), int(0 < int(r["rank_500"]) <= 5), int(r["show"])]
            for r in test]
    examples = [next(r for r in test if r["fix"].startswith(sha)) for sha in EXAMPLES]
    wanted = {r[key] for r in examples for key in ("fix", "target")}
    with gzip.open(ROOT / "data" / "drm.csv.gz", "rt", encoding="utf-8", newline="") as file:
        titles = {r["sha"]: r["subject"] for r in csv.DictReader(file) if r["sha"] in wanted}
    cases = [
        dict(fix=r["fix"][:12], target=r["target"][:12], title=titles[r["fix"]],
             linked=titles[r["target"]], distance=int(r["distance"]), tfidf=int(r["tfidf"]),
             score=float(r["confidence"]), ranks={w: int(r[f"rank_{w}"]) for w in WINDOWS})
        for r in examples
    ]
    return dict(cut=model["cutoff"], gate=gate, pool=pool, cases=cases,
                start=test[0]["date"], end=test[-1]["date"])


def build():
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
    # No user-supplied commit text is interpreted as markup or script.
    data = json.dumps(payload(), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    out = ROOT / "docs" / "explorer.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(template.replace("__DATA__", data.replace("<", r"\u003c")), encoding="utf-8")
    print("Wrote docs/explorer.html")


if __name__ == "__main__":
    build()
