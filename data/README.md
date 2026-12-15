# Data card

**Source.** Michel Maes Bermejo, Jesus M. Gonzalez-Barahona, Micael Gallego and Gregorio Robles. [A dataset of Linux Kernel commits](https://zenodo.org/records/10654193). Zenodo, February 13, 2024. DOI [10.5281/zenodo.10654193](https://doi.org/10.5281/zenodo.10654193). The source and this adapted data extract are distributed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). Changes are described below. No endorsement is implied.

The CSV pairs 90,760 fixes with earlier commits. The benchmark uses the published link as its label. A fix can cite several changes, so this label can omit other valid answers.

## Optional rebuild from public records

Run the following commands from the project root. The first command uses about 608 MB of network transfer on a new machine. The second reuses the raw archive. Both check the original MD5 values published by Zenodo. A normal training run uses the 5.2 MB bundled subset and needs neither command.

```sh
python -m audit.prepare --raw raw
python -m audit.validate_source --raw raw
```

| File | Published MD5 |
| --- | --- |
| bfc_bic.csv | `e85485df0fb2dd79810190d75f7b5995` |
| linux-commits-2023-11-12.json.gz | `d144024c1f612460d924c387f4f44085` |

The expected SHA-256 of the **decompressed** UTF-8 extract is `81e5aa3d4f9cb2fbe30245e2179b8020478b3ecefadb5568b09febfcd27d16ce`. Comparing decompressed bytes avoids platform-specific gzip headers.

## Transformations

One row per single-parent change touching a file whose path starts with `drivers/gpu/drm/`. The snapshot contains 93,088 such changes from July 2008 through November 2023. The narrower directory rule omits other parts of the graphics stack. There are five columns in `drm.csv.gz`.

| Field | Meaning |
| --- | --- |
| timestamp | Source updated_on value in Unix seconds. A full scan checked agreement with Git committer time. |
| sha | Full ID, used for joins and deterministic ordering within timestamp ties. |
| subject | First message line. Email-like tokens, HTTP(S) URLs and 7–40 digit hexadecimal words become markers. |
| path_terms | Sorted distinct lower-case alphanumeric words of length at least two from changed DRM paths, with the shared directory removed. Only past candidates supply path features. |
| linked_sha | Reference from the published pair table or empty. Used for cohort construction, ranking supervision and evaluation. Never a feature. |

Author fields, diffs, commit bodies and trailers are omitted. The associated archive contains only historical open-source data. Original public commit subjects can still mention people and products. The audit reads full messages separately to check labels.

## Query selection

Of 7,667 linked fixes, the pipeline removed 12 before the 2015 start or without 2,000 prior changes, 131 with blank, explicit reference or revert-like titles, 3,199 with a target already retained and 36 with an already retained normalized subject. Rules are applied in this order. A total of 4,289 queries remain. Keeping the first eligible instance of each target reduces repeated-label leakage but favors early fixes and changes the population. All historical changes remain available as candidates.

Outside-corpus, simultaneous, later or out-of-window targets receive zero credit. The test contains 16 targets outside the filtered corpus and 1,240 strictly prior ones. At depth 500, 914 of those 1,240 are too old. The test set still includes all 1,256 fixes.

## Audit and limitations

Of 4,289 included labels, 4,288 matched at least one parsed Fixes trailer. The unmatched training case still contains the linked ID in the message. All 1,256 test cases matched. Fifty test messages have more than one parsed trailer and two fix titles equal the target title ignoring case. The primary endpoint uses the single published label. A prediction naming a different valid link can count as a miss. A stricter follow-up subset requires exactly one parsed reference, an in-corpus target and different titles. The [remaining 1,191 cases](../results/source_audit.json) had a Hit@5 of 16.7% at 500 candidates and 27.0% at 2,000.

These historical fix titles can reveal implementation details learned during diagnosis. Developer labels, subsystem composition, time of commit and inclusion in this archive all introduce selection effects. The comparison is a controlled replay across timestamp windows, with no verified branch ancestry or causal claim.
