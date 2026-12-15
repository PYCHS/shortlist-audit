"""Linear shortlist ranker and a separate, unconditional Hit@5 probability model."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from math import log, sqrt
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from .history import year_start

FEATURES = ("title_cosine", "body_cosine", "path_match", "prefix_match",
            "log_days", "log_position")
GATE_FEATURES = ("top5_mass", "margin_1_2", "margin_5_6", "top_cosine",
                 "top_body_cosine", "top_path_match", "prefix_density", "top_log_days")
TOKEN = re.compile(r"[a-z0-9]{2,}")


def words(text):
    return sorted(set(TOKEN.findall(text.lower())))


def parts(text):
    prefix, sep, body = text.lower().partition(":")
    if sep and len(prefix) < 55:
        return prefix.strip(), body
    return "", text.lower()


class Index:
    """Binary term frequency, smoothed inverse document frequency and L2 normalization."""
    def __init__(self, docs, cutoff):
        df = Counter(t for doc in docs[:cutoff] for t in doc)
        self.idf = {w: 1 + log((1 + cutoff) / (1 + count)) for w, count in df.items()}
        self.default = 1 + log(1 + cutoff)
        locs, vals = defaultdict(list), defaultdict(list)
        for i, doc in enumerate(docs):
            for term, weight in self.encode(doc):
                locs[term].append(i)
                vals[term].append(weight)
        self.postings = {t: (np.asarray(v, dtype=np.int64), np.array(vals[t])) for t, v in locs.items()}

    def encode(self, doc):
        raw = [self.idf.get(t, self.default) for t in doc]
        norm = sqrt(sum(x*x for x in raw)) or 1.
        return [(t, x/norm) for t, x in zip(doc, raw)]

    def cosine(self, query, end, size):
        result = np.zeros(size)
        for t, weight in self.encode(query):
            if t not in self.postings:
                continue
            loc, val = self.postings[t]
            span = slice(bisect_left(loc, end-size), bisect_left(loc, end))
            result[end-1-loc[span]] += weight * val[span]
        return result


class Features:
    def __init__(self, h):
        self.h = h
        cut = h.earlier(year_start(2020))
        self.full = Index([words(s) for s in h.subject], cut)
        split_subjects = [parts(s) for s in h.subject]
        self.body = Index([words(b) for _, b in split_subjects], cut)
        self.path = Index([words(p) for p in h.paths], cut)
        self.prefix = np.array([p for p, _ in split_subjects], dtype=object)

    def panel(self, title, ts, window):
        end = self.h.earlier(ts)
        if end < window:
            raise ValueError("Insufficient prior history")
        sel = slice(end-window, end)
        pre, body = parts(title)
        times = self.h.time[sel][::-1]
        return np.column_stack((
            self.full.cosine(words(title), end, window),
            self.body.cosine(words(body), end, window),
            self.path.cosine(words(title), end, window),
            (self.prefix[sel][::-1] == pre) & bool(pre),
            np.log1p((ts-times)/86400.),
            np.log(np.arange(1, window+1)),
        ))


def choice_loss(w, x, target, penalty):
    """Mean negative log likelihood, one softmax per query, plus ridge penalty."""
    logits = x @ w
    normalizer = logsumexp(logits, axis=1)
    rows = np.arange(len(x))
    loss = np.mean(normalizer - logits[rows, target]) + penalty*(w @ w)/2
    residual = np.exp(logits - normalizer[:, None])
    residual[rows, target] -= 1.
    grad = np.einsum("ij,ijk->k", residual, x) / len(x) + penalty*w
    return loss, grad


def gate_loss(w, x, y, penalty):
    """Bernoulli log loss. Last column is the unpenalized intercept."""
    z = x @ w
    reg = w.copy()
    reg[-1] = 0.
    return (np.mean(np.logaddexp(0., z) - y*z) + penalty*(reg @ reg)/2,
            x.T @ (expit(z)-y)/len(y) + penalty*reg)


def fit(loss, x, y, penalty):
    result = minimize(loss, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B",
                      args=(x, y, penalty), options={"maxiter": 300, "gtol": 1e-7, "ftol": 1e-12})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def rank_of(scores, distance):
    """Return 0 for absent targets. Ties go to more recent candidates."""
    if not 1 <= distance <= len(scores):
        return 0
    i = distance-1
    return int(1 + np.count_nonzero(scores > scores[i]) + np.count_nonzero(scores[:i] == scores[i]))


def evidence(panel, scores):
    top = np.argsort(-scores, kind="stable")[:6]
    a, b, _, _, e, f = top
    mass = np.exp(scores[top[:5]] - logsumexp(scores)).sum()
    return np.array([mass, scores[a]-scores[b], scores[e]-scores[f], *panel[a, :3],
                     panel[:, 3].mean(), panel[a, 4]])


def design(x, center, scale):
    return np.column_stack(((x-center) / scale, np.ones(len(x))))
