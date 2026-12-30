"""Independent-query residual-label calibration. E0A reuses v1b laws and ridge objective."""
import hashlib
from math import comb
import time
import numpy as np
from scipy.special import expit, xlogy
from scipy.optimize import brentq
from scipy.stats import t, norm

GRID = np.array([.1, 1., 10., 100.])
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


SEED = 20261231
BATCH = 100


def cells():
    for n in [200, 750]:
        for q in [1., .15]:
            yield n, 'S1', q, 0., .5
            for target in [.005, .015, .035, .060]:
                def error(p):
                    j = law('S2', q, p)
                    return entropy(j, 0)-entropy(j, 1)-target
                yield n, 'S2', q, target, brentq(error, .5, .999, xtol=1e-14)
        yield n, 'S3', 1., .034216666259923, 2/3


def stratified(y, rng):
    # After shuffling within each class, distribute cyclically across five folds.
    b, n = y.shape
    assert n % 5 == 0
    order = np.argsort(y + rng.random(y.shape), axis=1)
    five = order.reshape(b, -1, 5).transpose(0, 2, 1)
    result = five[np.arange(b)[:, None], np.argsort(rng.random((b, 5)), axis=1)]
    # Partition check excludes overlap of every validation block with its complement.
    assert np.all(np.sort(result.reshape(b, n),axis=1)==np.arange(n))
    return result


def prepare(j):
    mask = j.sum(-1)>0
    ids = np.argwhere(mask)
    designs, truth = [], []
    for level in range(3):
        X, inv = np.unique(design(ids, level, True), axis=0, return_inverse=True)
        inv = inv.ravel()
        designs.append((X, inv))
        tab = j.sum(axis=tuple(range(2+level, 4)), keepdims=True)
        p = tab[..., 1]/np.maximum(tab.sum(-1), 1.e-100)
        truth.append(np.broadcast_to(p, mask.shape)[mask])
    return j[mask], designs, np.array(truth)


def nested(designs, tr, rng):
    b, n = tr.shape
    inner = stratified(tr%2, rng)
    # Features are intrinsic simulated votes. There is no query-dependent neighbour pool.
    chunks = tr[np.arange(b)[:, None, None], inner]
    preds, lams = [], []
    for X, inv in designs:
        m = len(X)
        keys = (np.arange(b*5).reshape(b, 5, 1)*m + inv[chunks//2])*2 + chunks%2
        counts = np.bincount(keys.ravel(), minlength=b*5*m*2).reshape(b, 5, m, 2)
        loss, lam = fit(X, counts)
        preds.append(loss[:, inv])
        lams.append(lam)
    return np.stack(preds, 1), np.stack(lams, 1)


def evaluate(tr, te, designs, rng):
    loss, lam = nested(designs, tr, rng)
    i = np.arange(len(tr))[:, None, None]
    k = np.arange(3)[None, :, None]
    real = loss[i, k, te[:, None]//2, te[:, None]%2]
    prob = np.exp(-loss[i, k, te[:, None]//2, 1])
    return real[:, :1]-real[:, 1:], abs(prob[:, 1:]-prob[:, :1]), lam


def sample(mass, rng, b, n):
    return rng.choice(mass.size, size=(b, n), p=mass.ravel())


def reference(mass, designs, n, rng, number):
    pop = []
    for start in range(0, number, BATCH):
        b = min(BATCH, number-start)
        data = sample(mass, rng, b, n)
        tr = stratified(data%2, rng)[:, 1:].reshape(b, -1)
        loss, _ = nested(designs, np.take_along_axis(data, tr, 1), rng)
        risk = (loss*mass).sum((2, 3))
        pop.append(risk[:, :1]-risk[:, 1:])
    return np.vstack(pop)


def run_cell(args):
    idx, cell, reps, refs, out = args
    n, case, q, target, p = cell
    start = time.time()
    j = law(case, q, p)
    mass, designs, truep = prepare(j)
    theory = np.array([entropy(j, 0)-entropy(j, k) for k in (1, 2)])
    theory[abs(theory)<1.e-12] = 0.
    assert abs(theory[1]-target)<1.e-10
    pop = reference(mass, designs, n, np.random.default_rng([SEED, idx, 1]), refs)
    rng = np.random.default_rng([SEED, idx, 2])
    data = sample(mass, rng, reps, n)
    oracle = -np.log(np.where(data[None]%2, truep[:, data//2], 1-truep[:, data//2]))
    exact = (oracle[:1]-oracle[1:]).transpose(1, 0, 2)
    if case=='S1':
        exact[:]=0.
    if case=='S3':
        exact[:, 0]=0.
    fold = np.empty((reps, 10, 5, 2))
    activity = np.empty_like(fold)
    lam = np.empty((reps, 10, 5, 3))
    oof = np.zeros((reps, n, 2))
    assignments = np.empty((reps, 10, n), dtype='uint8')
    for r in range(10):
        perm = stratified(data%2, rng)
        for f in range(5):
            test = perm[:, f]
            train = np.delete(perm, f, axis=1).reshape(reps, -1)
            for i in range(0, reps, BATCH):
                s = slice(i, i+BATCH)
                row = np.arange(reps)[s, None]
                tr, te = data[row, train[s]], data[row, test[s]]
                diff, change, best = evaluate(tr, te, designs, rng)
                fold[s, r, f] = diff.mean(-1)
                activity[s, r, f] = change.mean(-1)
                lam[s, r, f] = best
                assignments[row, r, test[s]]=f
                oof[row, test[s]] += diff.transpose(0, 2, 1)/10
    assert np.allclose(oof.mean(1), fold.mean((1, 2)), atol=1.e-12)
    np.savez_compressed(out/f'cell{idx:02d}.npz', theory=theory, pop=pop, data=data,
                        fold=fold, activity=activity, lam=lam, oof=oof, oracle=exact,
                        assignments=assignments)
    elapsed=time.time()-start
    print(idx, case, q, n, target, round(elapsed, 2), flush=True)
    return dict(id=idx, elapsed_s=elapsed, exceptions=0,
                data_sha256=hashlib.sha256(data.tobytes()).hexdigest(),
                outer_sha256=hashlib.sha256(assignments.tobytes()).hexdigest())



EPS = .005
NAMES = ('prop','near')


def inference(mean, se, df, active, oracle=False):
    """Each row compares two paired contrasts on one independent dataset."""
    crit = t.ppf(.975, df)
    bound = t.ppf(.95, df)
    z = np.divide(mean,se, out=np.zeros_like(mean), where=se>0)
    z[(se==0)&(mean>0)] = np.inf
    z[(se==0)&(mean<0)] = -np.inf
    p = t.sf(z,df)
    p[(mean==0)&(se==0)] = 1.
    small = p.min(axis=1,keepdims=True)
    adj = np.minimum(1.,np.maximum(2*small,p))
    hi=mean+bound*se
    raw=(hi<EPS).all(1)
    valid=(hi>=0).all(1)
    diff=active.min(1)
    def pass_upper(threshold):
        return raw if oracle else raw & valid & (diff>=threshold)
    return dict(delta_mean=mean,se=se,t_stat=z,p_raw=p,p_holm=adj,
                lo95=mean-crit*se,hi95=mean+crit*se,upper95=hi), dict(
                detected=(adj<.05).any(1),raw=raw,nonnegative=pass_upper(0.),
                guarded=pass_upper(.001),strict=pass_upper(.005),
                negative=(~valid),inactive=(diff<.001))


def intervals(a):
    oof, fold=a['oof'], a['fold'].reshape(len(a['fold']),50,2)
    n=oof.shape[1]
    oracle=a['oracle'].transpose(0,2,1)
    active=a['activity'].mean((1,2))
    for name, mean, se, df in [
            ('NB',fold.mean(1),fold.std(1,ddof=1)*np.sqrt(.27),49),
            ('OOF',oof.mean(1),oof.std(1,ddof=1)/np.sqrt(n),n-1),
            ('Oracle',oracle.mean(1),oracle.std(1,ddof=1)/np.sqrt(n),n-1)]:
        yield name, *inference(mean,se,df,active,name=='Oracle')


def wilson(rate, number):
    z = norm.ppf(.975)
    mid = rate + z*z/(2*number)
    width = z*np.sqrt((rate*(1-rate)+z*z/(4*number))/number)
    return (mid-width)/(1+z*z/number), (mid+width)/(1+z*z/number)
