"""Support-only readout controls with the original out-of-fold RCMA metric."""

from study import *
from unified_spatial_moe import gram, centered
from p0_features import tracking, MUSIC_STARTS
import copy
from itertools import combinations

DUET = ("NH", "CI")


def full(a):
    n = 504 if a.n == "kul" else GRIDS[a.n][-1]
    groups = list(draws(a, {n}))
    assert len(groups) == 1
    return groups[0][2:]


def prior(n, key):
    if n != "kul":
        return gpu(array(n, key).copy()).double()
    return gpu(np.load(WORK / "kul_P.npy") if key == "P" else np.load(WORK / "kul.npz")["full"]).double()


def factors(a):
    result = []
    for key in ["P", "C"]:
        pool = []
        fold = []
        for n in DUET if a.n in DUET else [a.n]:
            d = data_dict(n)
            vals = prior(n, key)
            for i, p in enumerate(a.people if n == a.n else np.unique(d["person"])):
                mask = (d["person"] == p) & ~d["query"]
                ids = np.stack(
                    [np.flatnonzero(mask & (d["trial"] == t)) for t in np.unique(d["trial"][mask])]
                )
                pool.append(vals[ids])
                fold.append(i % 4)
        pool = torch.stack(pool)
        result.append([fit_metric(pool[np.array(fold) != f].flatten(0, 1)) for f in range(4)])
    return result


def whiten(a, x, factors):
    result = torch.empty_like(x, dtype=torch.double)
    for f, L in enumerate(factors):
        result[f::4] = transform(x[f::4].flatten(0, 1), L).reshape(x[f::4].shape)
    return result


def original(a, L):
    x = [whiten(a, prior(a.n, k)[a.ids], l) for k, l in zip(["P", "C"], L)]
    for j, v in enumerate(x):
        torch.testing.assert_close(v @ v.mT, a.grams[:, j], atol=1e-4, rtol=2e-5)
    return x


def with_grams(a, x):
    b = copy.copy(a)
    b.grams = torch.stack([u @ u.mT for u in x], 1)
    return b


def replace(a, other, mask, order=None):
    b = copy.copy(a)

    def mix(x, y):
        out = x.clone()
        out[mask] = y[mask] if order is None else y[order][mask]
        return out

    for k in ["space", "band", "t", "mirror", "spec", "labels"]:
        setattr(b, k, mix(getattr(a, k), getattr(other, k)))
    b.native = {k: mix(x, other.native[k]) for k, x in a.native.items()}
    return b


def metrics(z, y):
    pred = z.argmax(-1)
    return np.stack([(pred == c).astype(float)[..., y == c].mean(-1) for c in np.unique(y)]).mean(0)


@torch.no_grad()
def run(a, s, q, nets, query=None):
    # One support and one query per person, optional extra timing conditions.
    n = len(s)
    assert all(not np.intersect1d(u, v).size for u, v in zip(s, q))
    ii = np.arange(n)[:, None]
    if query is None:
        query = a.t[ii, q][:, None]
    pred = None
    for side in np.unique(a.r):
        rows = s[a.r[ii, s] == side].reshape(n, -1)
        m = rows.shape[1]
        ids = np.column_stack([rows, q])
        P, S = a.priors(gpu(np.arange(n)), gpu(ids), gpu(rows))
        for seed, net in nets.items():
            p, l = net.features(a.band.flatten(0, 1), a.space.flatten(0, 1), a.task)
            P["tokens"] = gram(p.reshape(*a.ids.shape, -1)[ii, ids], m)
            S["learned"] = gram(l.reshape(*a.ids.shape, -1)[ii, ids], m)
            z, ex = net(a.task, P, S, net.tracks(a.t[ii, rows]), net.tracks(query), a.labels[ii, rows])[
                :2
            ]
            out = torch.stack([z] + [v.expand_as(z) for v, w in ex], 1)
            assert out.isfinite().all()
            if pred is None:
                pred = {}
            if seed in pred:
                out = torch.where(gpu(a.r[ii, q] == side)[:, None, None, :, None], out, pred[seed])
            pred[seed] = out
    for seed, v in pred.items():
        for j, row in enumerate(v.cpu().numpy()):
            for model, z in zip(["joint", "P", "S", "T"], row):
                for h, value in enumerate(metrics(z, a.y[j, q[j]])):
                    yield (a.n, a.people[j], seed, model, h, value)


BASE = "dataset person seed model condition window".split()


def group_splits(a, s, q):
    if a.n == "kul":
        t = pd.read_csv(PUB / "kul_trials.csv")
        group = np.array([t[t.person == p].part.values for p in a.people])
        assert np.all(group == np.tile(np.arange(1, 5), 2))
        # Hold paired materials with both sides represented in each split.
        choices = []
        for i, g in enumerate(group):
            valid = [
                pair
                for pair in combinations(range(1, 5), 2)
                if a.y[i, np.isin(g[a.trial[i]], pair)].mean() == 0.5
            ]
            assert valid
            choices.append(valid[0])
        test = np.stack([np.isin(g[t], pair) for g, t, pair in zip(group, a.trial, choices)])
        masks = [test, ~test]
    else:
        masks = [a.trial % 4 == f for f in range(4)]
    ii = np.arange(len(s))[:, None]
    for test in masks:
        ss = s[~test[ii, s]].reshape(len(s), -1)
        qq = q[test[ii, q]].reshape(len(q), -1)
        for i in range(len(s)):
            assert not set(a.trial[i, ss[i]]) & set(a.trial[i, qq[i]])
            for side in np.unique(a.r):
                assert all(len(set(a.y[i, v[a.r[i, v] == side]])) == 2 for v in (ss[i], qq[i]))
        yield ss, qq


@torch.no_grad()
def controls(n, nets):
    a = load(n)
    s, q = full(a)
    L = factors(a)
    x = original(a, L)
    mask = np.zeros_like(a.ids, bool)
    mask[np.arange(len(s))[:, None], s] = True
    rows = []

    def record(b, method, ss=s, qq=q, query=None, donors=None, fold=0):
        for row in run(b, ss, qq, nets, query):
            i = list(a.people).index(row[1])
            rows.append(
                (*row, method, fold, a.people[donors[i] if donors is not None else i], ss.shape[1])
            )

    record(a, "personal")
    # Fixed other-person support, same metric fold, matched rows. All donors in that fold.
    for step in range(1, (len(s) + 3) // 4):
        donors = np.arange(len(s))
        for f in range(4):
            donors[f::4] = np.roll(donors[f::4], step)
        assert (donors != np.arange(len(s))).all() or step >= len(s) // 4
        np.testing.assert_array_equal(a.r[donors], a.r)
        np.testing.assert_array_equal(a.slot[donors], a.slot)
        u = replace(a, a, mask, donors)
        y = []
        for v in x:
            t = v.clone()
            t[mask] = v[donors][mask]
            y.append(t)
        record(with_grams(u, y), "fixed_donor", donors=donors, fold=step)
    if n in (*DUET, "kul"):
        for f, (ss, qq) in enumerate(group_splits(a, s, q)):
            record(a, "held_readout", ss, qq, fold=f)
    if n in DUET:
        with np.load(DATA / f"{n}.npz") as d:
            ix = a.ids[np.arange(len(s))[:, None], q].ravel()
            raw = d["raw"][ix]
            trial = d["trial"][ix]
            slot = d["slot"][ix]
            ts = torch.stack(
                [
                    gpu(tracking(raw, trial, slot, h)).reshape(len(s), q.shape[1], 2, 684)
                    for h in range(-5, 6)
                ],
                1,
            )
            torch.testing.assert_close(ts[:, 5], a.controls[:, 0], atol=1e-5, rtol=1e-4)
            record(a, "shift", query=ts)
    df = pd.DataFrame(rows, columns=BASE + ["method", "fold", "source", "budget"])
    df = df[(df.method != "fixed_donor") | (df.person != df.source)]
    df.to_csv(WORK / f"{n}_controls.csv", index=False)
    print(n, df[df.model == "joint"].groupby("method").window.mean(), flush=True)


if __name__ == "__main__":
    nets = {s: getnet(s) for s in SEEDS}
    for n in sys.argv[1:] or ["NH", "CI", "kul", "musin", "dtu", "nmedt"]:
        controls(n, nets)
    pd.concat(
        [pd.read_csv(WORK / f"{n}_controls.csv", dtype={"person": str, "source": str}) for n in FIVE]
    ).to_csv(PUB / "controls.csv.gz", index=False)
