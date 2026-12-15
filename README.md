# Ranking Linux graphics commits from a fix title

During my **Intel internship**, I worked on ranking commits that might have introduced a graphics driver regression. When the right commit didn’t make the top five, I wanted to know why. Did the model rank it too low, or was it missing from the search window?

That question and [**UC Berkeley’s public CS 189/289A lectures**](https://people.eecs.berkeley.edu/~jrs/189/) inspired this independent project. It applies logistic regression and decision theory to 1,256 Linux graphics fixes from 2022–23. The experiment uses only public data and no Intel code.

For each fix, the model uses the title to rank earlier commits. A hit means the developer’s `Fixes` reference appears in the top five.

[Two-page report](docs/shortlist-audit.pdf) · [Model and evaluation](docs/method.md) · [Per-fix predictions](results/predictions.csv)

## A ranking error in i915

An [i915 fix](https://github.com/torvalds/linux/commit/751a9d69b19702af35b0fedfb8ff362027c1cf0c) points to a change in [`lib/stackdepot`](https://github.com/torvalds/linux/commit/2dba5eb1c73b6ba2988ced07250edeac0f8cbf5a). A TF-IDF search ranked that change third. The trained model put it 64th. All five commits it suggested had the same `drm/i915` prefix as the fix.

Removing the prefix bonus moved the linked commit up to second place. The same adjustment [recovered 8 hits and lost 16](results/prefix_check.json) across the full test set, so the published model keeps the bonus.

## How far back to search

In [another fix](https://github.com/torvalds/linux/commit/025654ae429112aabf6875870c06d6a7ee475104), the linked commit was 581 changes back. A search of the previous 500 couldn't find it. With 2,000 candidates, the same model ranked it third.

| Earlier commits searched | References in range | Hits in the top five | Hit rate across all 1,256 fixes |
| ---: | ---: | ---: | ---: |
| 100 | 97 | 76 | 6.1% |
| 500 | 326 | 205 | 16.3% |
| 2,000 | 586 | 330 | 26.3% |

At 500 candidates, the ranker found 205 of the 326 references in range (62.9%). The other 930 fixes had no chance of a hit. Expanding the search to 2,000 brought 143 references into the top five and pushed 18 out. That works out to **125 more hits** with the same weights and review budget.

For comparison, switching from title TF-IDF to a conditional logit ranker at 500 candidates added 14 hits (191 to 205). The [paired monthly bootstrap](results/summary.json) gives a 95% interval of 0.0 to 2.3 percentage points for the model change and 8.1 to 11.9 points for the wider search.

## Which lists to show

A separate logistic regression estimates whether the top five will contain the reference. The cutoff showed roughly a quarter of lists on the 2021 validation set. Applied unchanged to the 500-candidate test run, it showed 357 lists.

Of those 357, 142 were hits and 215 were misses. The cutoff kept 69.3% of the original 205 hits while showing 28.4% of the lists. It also hid 63 useful leads. The model was overconfident on average, predicting 22.0% success against an observed 16.3%.

To try a different cutoff, download [the standalone HTML file](https://github.com/PYCHS/shortlist-audit/raw/refs/heads/main/docs/explorer.html) and open it in a browser. All calculations run locally.

## Reproduce the two examples

Use Python 3.11 or newer. The [data extract](data/README.md) and fitted weights are included.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m audit.inspect_case 751a9d69
python -m audit.inspect_case 751a9d69 --drop-prefix
python -m audit.inspect_case 025654ae
python -m audit.inspect_case 025654ae --window 2000
```

These commands retrain the models, check the prefix effect, rebuild the explorer and run the tests.

```sh
python -m audit.run
python -m audit.prefix_check
python -m audit.explore
python -m unittest discover -s tests -v
```

Use `python -m audit.run --out scratch` to compare a fresh run with the saved results. The reference run used Python 3.13.1, NumPy 2.5.5 and SciPy 1.18.1.

## What the replay can tell us

A fix title can give away details that an engineer wouldn't know when a bug first appeared. The search uses commit timestamps across branches, so some candidates may never have been in the failing build. The results measure retrieval of a recorded link. Testing a debugging assistant in practice would require the original reports and verified build ranges.

The [data](https://doi.org/10.5281/zenodo.10654193) come from Maes Bermejo et al. (2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [data card](data/README.md) documents filtering and attribution.

Codex helped design and run the experiments, write the implementation and tests, and draft the analysis.
