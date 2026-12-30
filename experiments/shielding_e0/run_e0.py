"""E0.1: independent synthetic queries for residual-label detection."""
import argparse
import csv
import hashlib
import json
from math import comb
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.special import expit, xlogy
from scipy.stats import t

GRID = np.array([.1, 1., 10., 100.])
SEED = 20261230
SIZES = (160, 600, 5000)


def binom(n, p):
    return np.array([comb(n, i)*p**i*(1-p)**(n-i) for i in range(n+1)])


def law(case, q, p):
    """Joint P(G, core count, residual count, nearest bit, Y)."""
    joint = np.zeros((2, 6, 16, 2, 2))
    if case in ('visible', 'hidden'):
        for a in (0, 1):
            for u in (-1, 1):
                prob = .25 + .5*a + p*u
                count = (9 if u == 1 else 6) if case == 'visible' else 8
                near = count/15 if case == 'visible' else float(u == 1)
                joint[1, 1+3*a, count] += .25*np.outer([1-near, near], [1-prob, prob])
        return joint
    if case not in ('S1', 'S2', 'S3', 'dilute'):
        raise ValueError(case)
    for g, pg in enumerate([1-q, q]):
        for y in (0, 1):
            core = binom(5, (1+y)/3)
            hit = p if g and case != 'S1' else .5
            prob = hit if y else 1-hit
            for bit, pb in enumerate([1-prob, prob]):
                if case == 'S3':
                    # The two endpoints always sum to one.
                    offset, tail = 1, binom(13, .5)
                else:
                    offset = bit
                    tail = binom(14, prob if case == 'S2' else .5)
                joint[g, :, offset:offset+len(tail), bit, y] = (
                    .5*pg*pb*np.outer(core, tail))
    return joint


def entropy(joint, level):
    m = joint.sum(axis=tuple(range(2+level, 4)))
    return (xlogy(m.sum(-1), m.sum(-1)).sum() - xlogy(m, m).sum())


def cases():
    def gain(j):
        return entropy(j, 0)-entropy(j, 1)
    s3 = law('S3', 1, 2/3)
    target = entropy(s3, 0)-entropy(s3, 2)
    p = brentq(lambda v: gain(law('S2', 1, v))-target, .5, .8)
    for q in (1., .15):
        for case, hit in [('S1', .5), ('S2', p), ('S3', 2/3), ('dilute', 2/3)]:
            yield case, q, hit
    yield 'S2', .15, .605
    for a in (.04, .05):
        yield 'visible', 1., a
        yield 'hidden', 1., a


def design(x, level, flex):
    g, s, r, b = x.T
    cols = [(2*s-5)/np.sqrt(5), (2*r-15)/np.sqrt(15), 2*b-1][:level+1]
    cols = [v for v in cols if np.ptp(v)]
    if np.ptp(g):
        cols = [g] + cols + ([g*v for v in cols] if flex else [])
    return np.column_stack([np.ones(len(x))]+cols)


def solve(X, counts, lam):
    """Batch ridge logistic regressions on grouped samples. No intercept penalty."""
    total = counts.sum(-1)
    pos = counts[..., 1]
    d = X.shape[1]
    ridge = np.broadcast_to(lam, (len(total),))[:, None]*np.r_[0., np.ones(d-1)]
    outer = (X[:, :, None]*X[:, None, :]).reshape(len(X), -1)
    w = np.zeros_like(ridge)
    for _ in range(60):
        prob = expit(w@X.T)
        grad = (total*prob-pos)@X + ridge*w
        h = ((total*prob*(1-prob))@outer).reshape(-1, d, d)
        h[:, np.arange(d), np.arange(d)] += ridge
        step = np.linalg.solve(h, grad[..., None])[..., 0]
        if np.max(np.abs(step)) < 1.e-10:
            return w
        w -= step / np.maximum(1., np.max(abs(step), axis=1, keepdims=True)/3.)
    raise RuntimeError('ridge fit did not converge')


def losses(w, X):
    z = w@X.T
    return np.stack([np.logaddexp(0, z), np.logaddexp(0, -z)], -1)


def fit(X, folds):
    n, k, m, _ = folds.shape
    total = folds.sum(1)
    train = (total[:, None]-folds).reshape(n*k, m, 2)
    valid = folds.reshape(n*k, m, 2)
    scores = []
    for lam in GRID:
        w = solve(X, train, lam)
        scores.append((losses(w, X)*valid).sum((1, 2)).reshape(n, k).sum(1))
    best = GRID[np.argmin(scores, axis=0)]
    return losses(solve(X, total, best), X), best


def draw(joint, n, reps, rng):
    # First 5 cells are independent training folds; last is held out.
    probs = joint.ravel()
    train = rng.multinomial(n//5, probs, size=(reps, 5))
    test = rng.multinomial(n//4, probs, size=(reps, 1))
    return np.concatenate([train, test], axis=1).reshape(reps, 6, *joint.shape)


def permute(joint, raw, case, rng):
    # Permute within G and each fold separately. Columns denote the shuffled block.
    keep = (1, 2, 4) if case == 'S3' else (1, 4)
    move = (3,) if case == 'S3' else (2, 3)
    out = raw.copy()
    null = np.zeros_like(joint)
    for g in range(2):
        mass = joint[g].sum()
        if not mass:
            continue
        null[g] = (joint.sum(move, keepdims=True)[g] *
                   joint.sum(keep, keepdims=True)[g]/mass)
        axes = tuple(i-1 for i in keep+move)
        for src, dest in zip(raw.reshape(-1, *joint.shape), out.reshape(-1, *joint.shape)):
            table = src[g].transpose(axes)
            k = int(np.prod(table.shape[:len(keep)]))
            table2 = table.reshape(k, -1)
            rows = np.repeat(np.arange(k), table2.sum(1))
            cols = np.repeat(np.arange(table2.shape[1]), table2.sum(0))
            rng.shuffle(cols)
            new = np.bincount(rows*table2.shape[1]+cols, minlength=table2.size)
            dest[g] = new.reshape(table.shape).transpose(np.argsort(axes))
    return null, out

def evaluate(joint, raw, meta, oracle, summary, detail):
    mask = joint.sum(-1) > 0
    x = np.argwhere(mask)
    mass = joint[mask]
    assert np.isclose(mass.sum(), 1.)
    folds = raw[:, :5, mask, :]
    test = raw[:, 5, mask, :]
    nt = meta['train']//4
    assert np.all(folds.sum((2, 3)) == meta['train']//5) and np.all(test.sum((1, 2)) == nt)
    cache = {}
    optimum = {}
    bayes = [entropy(joint, i) for i in range(3)]
    delta = {}
    for family in ('add', 'flex'):
        for level, name in enumerate(('core', 'prop', 'near')):
            X = design(x, level, family == 'flex')
            # Collapse rows that have the same observable inputs for training.
            key = (X.shape, X.tobytes())
            if key not in cache:
                mat, inv = np.unique(X, axis=0, return_inverse=True)
                inv = inv.ravel()
                group = np.eye(len(mat))[inv]
                grouped = (folds.transpose(0, 1, 3, 2)@group).transpose(0, 1, 3, 2)
                pred, best = fit(mat, grouped)
                full = pred[:, inv, :]
                opt = float((losses(solve(X, mass[None], 0.), X)*mass).sum())
                cache[key] = full, best, opt
            loss, best, opt = cache[key]
            optimum[family, name] = opt
            if level == 0:
                base = loss
            label = family+'_'+name
            delta[label] = (base-loss, bayes[0]-bayes[level],
                            optimum[family, 'core']-opt, best, loss)
            if meta['train'] == SIZES[0]:
                oracle.append({**{k:v for k,v in meta.items() if k != 'train'},
                               'model':label, 'bayes_loss':bayes[level],
                               'opt_loss':opt, 'bayes_gain':bayes[0]-bayes[level],
                               'opt_gain':optimum[family, 'core']-opt})
    for tag, a, b in [('model_gap', 'flex_prop', 'add_prop'),
                      ('repr_gap', 'flex_near', 'flex_prop')]:
        delta[tag] = (*(delta[a][i]-delta[b][i] for i in range(3)), None, None)
    for label, (diff, truth, opt, best, loss) in delta.items():
        pop = (mass*diff).sum((1, 2))
        obs = (test*diff).sum((1, 2))/nt
        se = np.sqrt(np.maximum(0., (test*diff**2).sum((1, 2))/nt-obs**2)/(nt-1))
        low = obs-t.ppf(.95, nt-1)*se
        fields = {**meta, 'model':label}
        reps = len(pop)
        metrics = {'pop_gain':pop, 'test_gain':obs, 'lower95':low}
        if best is not None:
            metrics.update(lam=best, pop_loss=(mass*loss).sum((1, 2)),
                           test_loss=(test*loss).sum((1, 2))/nt)
        for i in range(reps):
            detail.append({**fields, 'rep':i, **{k:v[i] for k,v in metrics.items()}})
        row = {**fields, 'reps':reps, 'bayes_gain':truth, 'opt_gain':opt}
        for key, v in metrics.items():
            if key in ('lower95', 'lam'):
                continue
            sd = v.std(ddof=1)
            row.update({key:v.mean(), key+'_sd':sd, key+'_mcse':sd/np.sqrt(reps)})
        row.update(pop_positive=(pop>0).mean(), test_positive=(obs>0).mean(),
                   detected=(low>0).mean(), detected_count=int((low>0).sum()))
        summary.append(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reps', type=int, default=200)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    oracle, summary, detail = [], [], []
    for i, (case, q, p) in enumerate(cases()):
        joint = law(case, q, p)
        print(case, q, p, flush=True)
        for n in SIZES:
            rng = np.random.default_rng([SEED, i, n])
            raw = draw(joint, n, args.reps, rng)
            meta = dict(case=case, q=q, param=p, train=n, perm=0)
            evaluate(joint, raw, meta, oracle, summary, detail)
            if case in ('S2', 'S3'):
                null, shuffled = permute(joint, raw, case, rng)
                evaluate(null, shuffled, dict(meta, perm=1), oracle, summary, detail)
    for name, rows in [('oracle', oracle), ('summary', summary), ('replicates', detail)]:
        with (out/(name+'.csv')).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    config = dict(seed=SEED, sizes=SIZES, reps=args.reps, grid=GRID.tolist(),
                  numpy=np.__version__, scipy=scipy.__version__, python=platform.python_version(),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'config.json').write_text(json.dumps(config, indent=2)+'\n')


if __name__ == '__main__':
    main()
