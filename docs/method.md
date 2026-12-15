# Ranking and evaluation

## Data split

The query is the first line of a fix message. The model can use the titles, changed paths and timestamps of earlier commits. It never sees the fixing patch, its paths, the rest of the message or the linked SHA while scoring. The path of the fix determines whether it belongs in the DRM dataset.

For each query, the search walks back from the fix timestamp, skipping every commit with that same timestamp. Earlier commits sort by descending time, then descending SHA. A January fix can become a candidate in February. Its label never enters the score. The IDF weights, fitted models and cutoff stay fixed during testing.

| Stage | UTC period | Fixes | Fitted information |
| --- | --- | ---: | --- |
| Rank | 2015–19 | 1,823 | Train conditional model on 619 in-pool cases. Fit IDF on all retained historical changes before 2020, including warm-up. |
| Estimate a hit | 2020 | 587 | Fit a binary logistic regression to successes and failures of the frozen ranker. |
| Select a cutoff | 2021 | 623 | Use the 75th percentile of scores, corresponding to a target review share near one quarter. |
| Test | 2022–Nov 2023 | 1,256 | Evaluate all policies on the same fixes. |

## Candidate recall and Hit@5

Let $A$ be the event that the linked change belongs to the candidate set, and $H$ that it appears in the first five. Because $H$ implies $A$,

$$P(H) = P(A) P(H \mid A).$$

At depth 500, $326/1256 \times 205/326 = 205/1256$. For an absent target the recorded rank is 0, and reciprocal rank is defined to be zero. For present targets reciprocal rank is $1/r$. Random selection without replacement has conditional success probability $5/W$ for these window sizes. It also needs the $P(A)$ factor for the all-case result.

## Conditional logit ranker

Each title vector uses unique lower-case alphanumeric tokens of length at least two, binary term frequency and IDF $1+\log((1+N)/(1+df))$. A term unseen during training uses $df=0$. Each field has its own training document frequencies. L2 normalization yields cosine scores. There are six features per query-candidate pair.

1. Cosine of the complete titles.
2. Cosine after removing a short prefix before the first colon. Here “body” in code means the remainder of the **title**.
3. Cosine of the query title against earlier changed-path terms, using the path index.
4. An indicator that both titles have the same nonempty prefix.
5. The natural logarithm of one plus age in days.
6. The natural logarithm of one-based position in the reverse-time candidate list.

For feature vector $x_{ij}$, score $s_{ij}=w^T x_{ij}$ and the correct index $t_i$, minimize the following conditional negative log likelihood over the $n$ reachable training examples.

$$L(w)=\frac1n \sum_i \left[\log \sum_j e^{s_{ij}}-s_{i,t_i}\right]+\frac{0.001}{2}\lVert w\rVert^2.$$

$$\nabla L=\frac1n\sum_i \left[\sum_j p_{ij}x_{ij} - x_{i,t_i}\right]+0.001w,\quad p_{ij}=\frac{e^{s_{ij}}}{\sum_k e^{s_{ik}}}.$$

The implementation uses log-sum-exp and an analytic gradient checked against finite differences. SciPy L-BFGS-B minimizes the objective. With one pool per query a common intercept cancels. Equal scores favor the earlier position in the reverse-time list. Weight fitting uses depth 500. The 100 and 2,000 comparisons rescore nested sets without fitting new weights.

## Predicting a hit

The softmax probabilities sum to one even if the linked change is missing. A second model estimates the chance of a hit across all queries, including those with $A=0$. Its eight inputs are top-five softmax mass, first/second and fifth/sixth score gaps, the three cosine features for the leading change, fraction of matching prefixes, and log age of the leader. Inputs are standardized using only the 2020 cohort.

With logit $z_i=b+v^Tu_i$ and binary outcome $y_i$, the penalty excludes the intercept. The code minimizes

$$\frac1m\sum_i [\log(1+e^{z_i})-y_i z_i] + \frac{0.03}{2}\lVert v\rVert^2.$$

The Brier score is the mean squared error of a probability forecast against the binary outcome. Test Brier scores were 0.243 for raw conditional mass, 0.139 for the constant 2020 hit rate and 0.116 for the estimated hit probability. The raw mass answers a different, conditional question. Its score illustrates the consequence of reusing it without adjustment. Average forecast bias remained positive.

The cutoff comes from the 75th percentile of validation scores. A team that knows the costs of mistakes and delays could instead compare expected losses. Under a hypothetical loss of $C_m$ for showing a miss, zero for showing a hit and $C_d$ for deferring, expected loss favors showing when $(1-p)C_m \le C_d$, provided the probability is reliable. These costs were not measured. The observed threshold has no optimality guarantee.

## Paired comparisons

For each test month, record its count and sum of paired indicator differences. Each of 4,000 bootstrap draws samples 23 calendar months with replacement. Divide the sum of the sampled differences by the sampled query count. Take the 2.5th and 97.5th percentiles, retaining query weighting and pairing. This is descriptive uncertainty for these months and fixed fitted models. It does not capture training variability, autocorrelation across months or transfer to a new project.

The no-time comparison refits the ranker with the last two features removed. The separate [prefix check](../results/prefix_check.json) sets a single coefficient to zero after noticing a failure. The i915 example prompted this check, so it is exploratory. The [stricter label check](../results/source_audit.json) also came after the main analysis. Both reuse the original fitted model.

## Baselines at 500 candidates

| Ranking rule | Hit@1 | Hit@5 | Mean reciprocal rank |
| --- | ---: | ---: | ---: |
| Most recent first | 0.2% | 1.0% | 0.008 |
| TF-IDF cosine on titles | 9.4% | 15.2% | 0.121 |
| Conditional logit, refitted without time features | 9.9% | 16.1% | 0.129 |
| Conditional logit, all six features | 9.8% | 16.3% | 0.129 |

Removing both time features cost three top-five hits. It slightly improved the fraction of targets ranked first. At this depth, five uniform random picks would hit about 0.26% of all queries.

## Project background

The five-commit review budget comes from the regression triage problem I worked on during my Intel internship. This independent experiment uses public Linux history and timestamp windows in place of internal reports and build ranges.

[UC Berkeley’s public CS 189/289A lectures (Spring 2025)](https://people.eecs.berkeley.edu/~jrs/189/) cover training and validation (1), [decision risk](https://people.eecs.berkeley.edu/~jrs/189/lec/06.pdf) (6), [logistic regression](https://people.eecs.berkeley.edu/~jrs/189/lec/10.pdf) and likelihood (10–12), and regularization (13). The grouped ranking objective and the Linux experiments are extensions of those ideas.

## Files

`audit/prepare.py` extracts public metadata. `history.py` defines the cohort and timestamp windows. `model.py` contains both objectives, evidence features and analytic derivatives. `run.py` trains and evaluates. `metrics.py` contains the bootstrap and risk-coverage curve. `inspect_case.py` independently reruns individual predictions with the saved model.

In `predictions.csv`, each post-training row includes a split, date, fixing SHA, target SHA, one-based distance, target status, baseline ranks and rank at each depth. Zero always denotes absence for rank and distance. The top-five IDs, conditional mass, estimated confidence and show decision refer to the 500-change model. In `risk_coverage.csv`, each point includes all cases tied at a score. The test curve is descriptive. Only the threshold selected on validation defines the stated policy.

To regenerate the two-page report for the saved run, install `reportlab>=4,<5` and run `python docs/build_brief.py`. The narrative and case descriptions are specific to the published results.
