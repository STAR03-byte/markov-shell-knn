"""Exploratory E0.1 check: evaluate known conditional probabilities on the same test sets."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

from run_e0 import entropy, SEED, SIZES, cases, law, draw


def logprob(j, level):
    m = j.sum(tuple(range(2+level, 4)), keepdims=True)
    return np.log(np.maximum(m, 1.e-100))-np.log(np.maximum(m.sum(-1, keepdims=True), 1.e-100))


def check(root):
    with (root/'replicates.csv').open() as f:
        data = list(csv.DictReader(f))
    for i, (case, q, p) in enumerate(cases()):
        if q != .15 or case not in ('S2', 'S3') or p == .605:
            continue
        joint = law(case, q, p)
        model, level = ('flex_prop', 1) if case == 'S2' else ('flex_near', 2)
        d = logprob(joint, level)-logprob(joint, 0)
        truth = float((joint*d).sum())
        for n in SIZES:
            rows = [r for r in data if r['case'] == case and float(r['param']) == p
                    and float(r['q']) == q and int(r['train']) == n
                    and r['perm'] == '0' and r['model'] == model]
            assert [int(r['rep']) for r in rows] == list(range(len(rows))) and rows
            assert abs(truth-(entropy(joint, 0)-entropy(joint, level))) < 1.e-12
            m = n//4
            test = draw(joint, n, len(rows), np.random.default_rng([SEED, i, n]))[:, -1]
            ax = (1, 2, 3, 4, 5)
            est = (test*d).sum(ax)/m
            se = np.sqrt(np.maximum((test*d**2).sum(ax)/m-est**2, 0.)/(m-1))
            width = se*t.ppf(.95, m-1)
            learned_upper = np.array([2*float(r['test_gain'])-float(r['lower95']) for r in rows])
            yield dict(case=case, train=n, test=m, reps=len(rows), bayes_gain=truth,
                       bayes_obs=est.mean(), bayes_sd=est.std(ddof=1),
                       bayes_detected=int((est > width).sum()),
                       fitted_detected=sum(float(r['lower95']) > 0 for r in rows),
                       bayes_upper_lt_005=int((est+width < .005).sum()),
                       fitted_upper_lt_005=int((learned_upper < .005).sum()))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    results = list(check(root))
    with (root/'posthoc.csv').open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)
